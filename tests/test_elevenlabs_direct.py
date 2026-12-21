"""Tests for S8: direct ElevenLabs adapter, pass: secrets, key capabilities, and fari sfx."""

from __future__ import annotations

import http.server
import json
import os
import stat
import struct
import threading
import wave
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
    pipeline,
    playback,
    policy,
    script,
    status as status_mod,
    telemetry,
    usage,
)
from fari.adapters.contract import SynthesisRequest
from fari.adapters.elevenlabs import (
    ElevenLabsAdapter,
    build_sound_effect_request,
    fetch_subscription,
    generate_sound_effect,
)
from fari.adapters.http_transport import (
    MissingPermissionError,
    PersistentHttpsClient,
    QuotaExhaustedError,
    classify_error,
)


def _start_mock_server(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _write_stub_pass(bin_dir: Path, body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script_path = bin_dir / "pass"
    script_path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script_path


def test_pass_credential_resolves_first_line_and_precedence(tmp_path):
    bin_dir = tmp_path / "bin"
    _write_stub_pass(
        bin_dir,
        'if [ "$1" = "show" ] && [ "$2" = "api/elevenlabs" ]; then\n'
        '  printf "sk_stub_first_line_secret\\nlogin: test\\nnotes: extra\\n"\n'
        "  exit 0\n"
        "fi\n"
        'echo "entry not found" >&2\n'
        "exit 1\n",
    )
    authinfo = tmp_path / ".authinfo"
    authinfo.write_text(
        "machine api.elevenlabs.io login apikey password sk_from_authinfo\n",
        encoding="utf-8",
    )
    keys_cfg = {
        "api.elevenlabs.io": {
            "tier": "free",
            "secret": "pass:api/elevenlabs",
            "capabilities": ["tts", "sfx"],
        }
    }
    stub_path = f"{bin_dir}:{os.environ.get('PATH', '')}"

    # pass: resolves after env and before ~/.authinfo.
    cred = credentials.resolve_credential(
        "elevenlabs",
        auth_host="api.elevenlabs.io",
        env_vars=("ELEVENLABS_API_KEY",),
        keys_config=keys_cfg,
        environ={"PATH": stub_path},
        authinfo_path=authinfo,
    )
    assert cred.secret == "sk_stub_first_line_secret"
    assert cred.source == "pass:api/elevenlabs"
    assert cred.declared_tier == "free"
    assert cred.declared_capabilities == ("tts", "sfx")

    # Environment variable still beats pass:.
    env_cred = credentials.resolve_credential(
        "elevenlabs",
        auth_host="api.elevenlabs.io",
        env_vars=("ELEVENLABS_API_KEY",),
        keys_config=keys_cfg,
        environ={"PATH": stub_path, "ELEVENLABS_API_KEY": "sk_from_env_override"},
        authinfo_path=authinfo,
    )
    assert env_cred.secret == "sk_from_env_override"
    assert env_cred.source == "env:ELEVENLABS_API_KEY"


def test_pass_credential_failure_modes_give_clear_errors(tmp_path):
    keys_cfg = {"api.elevenlabs.io": {"secret": "pass:missing-entry"}}

    # 1. pass binary not on PATH.
    with pytest.raises(credentials.MissingCredentialError, match="pass command not found"):
        credentials.resolve_credential(
            "elevenlabs",
            auth_host="api.elevenlabs.io",
            env_vars=("ELEVENLABS_API_KEY",),
            keys_config=keys_cfg,
            environ={"PATH": str(tmp_path / "empty-bin")},
        )

    # 2. Non-zero exit code.
    bin_fail = tmp_path / "bin-fail"
    _write_stub_pass(bin_fail, 'echo "gpg decryption failed" >&2\nexit 2\n')
    with pytest.raises(credentials.MissingCredentialError, match="gpg decryption failed"):
        credentials.resolve_credential(
            "elevenlabs",
            auth_host="api.elevenlabs.io",
            env_vars=("ELEVENLABS_API_KEY",),
            keys_config=keys_cfg,
            environ={"PATH": f"{bin_fail}:{os.environ.get('PATH', '')}"},
        )

    # 3. Empty first line.
    bin_empty = tmp_path / "bin-empty"
    _write_stub_pass(bin_empty, 'printf "\\nsecond-line\\n"\nexit 0\n')
    with pytest.raises(credentials.MissingCredentialError, match="empty first line"):
        credentials.resolve_credential(
            "elevenlabs",
            auth_host="api.elevenlabs.io",
            env_vars=("ELEVENLABS_API_KEY",),
            keys_config=keys_cfg,
            environ={"PATH": f"{bin_empty}:{os.environ.get('PATH', '')}"},
        )

    # 4. Timeout.
    bin_slow = tmp_path / "bin-slow"
    _write_stub_pass(bin_slow, "sleep 5\n")
    with pytest.raises(credentials.MissingCredentialError, match="timed out"):
        credentials.resolve_credential(
            "elevenlabs",
            auth_host="api.elevenlabs.io",
            env_vars=("ELEVENLABS_API_KEY",),
            keys_config=keys_cfg,
            environ={"PATH": f"{bin_slow}:{os.environ.get('PATH', '')}"},
            pass_timeout=0.1,
        )

    # 5. Unsupported secret scheme (never echoes raw value).
    with pytest.raises(credentials.MissingCredentialError, match="pass:<entry>") as exc_info:
        credentials.resolve_credential(
            "elevenlabs",
            auth_host="api.elevenlabs.io",
            env_vars=("ELEVENLABS_API_KEY",),
            keys_config={"api.elevenlabs.io": {"secret": "sk_plaintext_should_not_echo"}},
            environ={},
        )
    assert "sk_plaintext_should_not_echo" not in str(exc_info.value)


def test_catalog_elevenlabs_rows_privacy_and_openrouter_capabilities():
    routes = catalog.load_catalog()
    for route_id, expected_model, expected_price in (
        ("elevenlabs:eleven-v4-turbo", "eleven_v4_turbo", 0.00004),
        ("elevenlabs:eleven-v4", "eleven_v4", 0.00008),
    ):
        spec = routes[route_id]
        assert spec.adapter == "elevenlabs"
        assert spec.provider == "elevenlabs"
        assert spec.model == expected_model
        assert spec.sample_rate == 24000
        assert spec.price_unit == "per_char"
        assert spec.standard_price == pytest.approx(expected_price)
        assert spec.default_voice == "Sarah"
        assert len(spec.voices) == 21
        assert len(spec.voice_id_map()) == 21
        assert spec.resolve_voice_id("Sarah") == "EXAVITQu4vr4xnSDxMaL"
        assert spec.resolve_voice_id("sarah") == "EXAVITQu4vr4xnSDxMaL"
        assert spec.resolve_voice_id("George") == "JBFqnCBsd6RMkjVDRZzb"
        assert set(spec.capabilities) == {"streaming", "multi_speaker_10", "audio_tags"}
        assert spec.privacy.requires_paid_tier is True
        assert spec.privacy.retention_claim == "retained"
        assert spec.free_tier_privacy is not None
        assert spec.free_tier_privacy.retention_claim == "retained"
        assert spec.free_tier_privacy.training_claim == "allowed"

        # Unknown key tier is refused; free tier requires --no-zdr --allow-training.
        unknown_claims = spec.privacy_for_tier("unknown", today=date(2026, 12, 19))
        with pytest.raises(policy.PolicyError, match="unknown training policy"):
            policy.check_privacy(
                stage="synth",
                route_name=route_id,
                claims=unknown_claims,
                policy=policy.PrivacyPolicy(zdr=False, allow_training=True),
                today=date(2026, 12, 19),
            )
        free_claims = spec.privacy_for_tier("free", today=date(2026, 12, 19))
        with pytest.raises(policy.PolicyError, match="--allow-training"):
            policy.check_privacy(
                stage="synth",
                route_name=route_id,
                claims=free_claims,
                policy=policy.PrivacyPolicy(zdr=False, allow_training=False),
                today=date(2026, 12, 19),
            )
        assert (
            policy.check_privacy(
                stage="synth",
                route_name=route_id,
                claims=free_claims,
                policy=policy.PrivacyPolicy(zdr=False, allow_training=True),
                today=date(2026, 12, 19),
            )
            == "training-allowed"
        )

    # OpenRouter ElevenLabs rows drop style and carry streaming + audio_tags.
    for or_route in ("openrouter:eleven-v4-turbo", "openrouter:eleven-v4"):
        spec = routes[or_route]
        assert "style" not in spec.capabilities
        assert set(spec.capabilities) == {"streaming", "audio_tags"}


def test_elevenlabs_request_builders_speech_vs_dialogue_and_context():
    routes = catalog.load_catalog()
    spec_turbo = routes["elevenlabs:eleven-v4-turbo"]
    spec_v4 = routes["elevenlabs:eleven-v4"]
    cred = credentials.ResolvedCredential(
        provider="elevenlabs",
        secret="sk_test_elevenlabs_secret_0001",
        source="pass:api/elevenlabs",
        fingerprint=credentials.fingerprint("sk_test_elevenlabs_secret_0001"),
        declared_tier="free",
        declared_capabilities=("tts", "sfx"),
    )

    # 1. Single speaker -> /text-to-speech/{voice_id}/stream with PCM 24k, model_id, previous/next text.
    ad_turbo = ElevenLabsAdapter(spec_turbo, cred, voice="Sarah")
    seg1 = script.Segment(id="seg-0001", render_key="k1", text="The harbour was still.", speaker="narrator")
    req1 = SynthesisRequest(
        segments=(seg1,),
        voice="Sarah",
        lang="a",
        previous_text="Earlier paragraph text.",
        next_text="Next paragraph text.",
    )
    path1, body1 = ad_turbo.build_request(req1)
    assert path1 == "/text-to-speech/EXAVITQu4vr4xnSDxMaL/stream?output_format=pcm_24000"
    assert body1["model_id"] == "eleven_v4_turbo"
    assert body1["text"] == "The harbour was still."
    assert body1["previous_text"] == "Earlier paragraph text."
    assert body1["next_text"] == "Next paragraph text."
    assert "previous_request_ids" not in body1
    assert "future_text" not in body1

    # 2. Two distinct speakers -> /text-to-dialogue/stream with inputs, model_id, capped previous/future_text.
    ad_v4 = ElevenLabsAdapter(
        spec_v4,
        cred,
        voice="Sarah",
        cast={
            "alice": {"voices": {"elevenlabs": "Sarah"}},
            "bob": {"voices": {"elevenlabs": "George"}},
        },
    )
    long_prev = "P" * 160
    long_next = "N" * 160
    seg_a = script.Segment(id="seg-0001", render_key="ka", text="Did you hear that?", speaker="alice")
    seg_b = script.Segment(
        id="seg-0002", render_key="kb", text="Yes, listen.", speaker="bob", style="whispers"
    )
    req_dlg = SynthesisRequest(
        segments=(seg_a, seg_b),
        voice="Sarah",
        lang="a",
        previous_text=long_prev,
        next_text=long_next,
    )
    path_dlg, body_dlg = ad_v4.build_request(req_dlg)
    assert path_dlg == "/text-to-dialogue/stream?output_format=pcm_24000"
    assert body_dlg["model_id"] == "eleven_v4"
    assert body_dlg["inputs"] == [
        {"text": "Did you hear that?", "voice_id": "EXAVITQu4vr4xnSDxMaL"},
        {"text": "[whispers] Yes, listen.", "voice_id": "JBFqnCBsd6RMkjVDRZzb"},
    ]
    assert len(body_dlg["previous_text"]) == 100
    assert len(body_dlg["future_text"]) == 100
    assert "next_text" not in body_dlg
    assert "previous_request_ids" not in body_dlg


def test_elevenlabs_adapter_streams_pcm_with_mock_server_and_neighbour_context(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    received: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(
                {
                    "path": self.path,
                    "api_key": self.headers.get("xi-api-key"),
                    "body": body,
                }
            )
            pcm = struct.pack("<h", 500) * 24000  # 1.0s at 24 kHz
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_mock_server(Handler)
    try:
        bin_dir = tmp_path / "bin"
        _write_stub_pass(bin_dir, 'printf "sk_mock_elevenlabs_key_12345\\n"\n')
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
        monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)

        routes = catalog.load_catalog()
        orig = routes["elevenlabs:eleven-v4-turbo"]
        routes["elevenlabs:eleven-v4-turbo"] = catalog.RouteSpec(
            **{**orig.__dict__, "base_url": base_url, "chunk_chars": 40, "first_chunk_chars": 40}
        )
        cfg = api.default_config()
        cfg["speech"]["route"] = "elevenlabs:eleven-v4-turbo"
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["library"]["keep"] = "nothing"
        cfg["routing"]["zdr"] = False
        cfg["routing"]["training"] = "allow"
        cfg["keys"] = {
            "api.elevenlabs.io": {
                "tier": "free",
                "secret": "pass:api/elevenlabs",
                "capabilities": ["tts", "sfx"],
            }
        }
        text = "First short paragraph here.\n\nSecond short paragraph here."
        result = pipeline.speak(text, cfg, today=date(2026, 12, 19), route_catalog=routes)
        assert result.audio_seconds == pytest.approx(2.0, abs=0.05)
        assert len(received) == 2
        by_chunk = sorted(
            received,
            key=lambda item: 0 if "First short paragraph" in item["body"].get("text", "") else 1,
        )
        assert by_chunk[0]["api_key"] == "sk_mock_elevenlabs_key_12345"
        assert by_chunk[0]["path"] == "/text-to-speech/EXAVITQu4vr4xnSDxMaL/stream?output_format=pcm_24000"
        assert by_chunk[0]["body"].get("previous_text") is None
        assert "Second short paragraph" in by_chunk[0]["body"].get("next_text", "")
        assert "First short paragraph" in by_chunk[1]["body"].get("previous_text", "")
        assert by_chunk[1]["body"].get("next_text") is None

        receipts = usage.read_all()
        assert len(receipts) == 1
        assert receipts[0]["credential_source"] == "pass:api/elevenlabs"
        assert receipts[0]["cost_basis"] == "free-tier"
        assert receipts[0]["actual_usd"] == 0.0
        assert "sk_mock_elevenlabs_key_12345" not in json.dumps(receipts[0])
    finally:
        server.shutdown()
        server.server_close()


def test_missing_permissions_401_recorded_once_and_disables_feature_with_one_notice(tmp_path):
    caps_path = tmp_path / "key-capabilities.json"
    calls = {"sfx": 0, "sub": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            calls["sfx"] += 1
            body = json.dumps(
                {
                    "detail": {
                        "status": "missing_permissions",
                        "message": "The API key you used is missing the permission sound_generation to execute this operation.",
                    }
                }
            ).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            calls["sub"] += 1
            body = json.dumps(
                {
                    "detail": {
                        "status": "missing_permissions",
                        "message": "The API key you used is missing the [user_read] permission.",
                    }
                }
            ).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server, base_url = _start_mock_server(Handler)
    try:
        secret = "sk_scoped_secret_no_sfx_or_user"
        cred = credentials.ResolvedCredential(
            provider="elevenlabs",
            secret=secret,
            source="pass:api/elevenlabs",
            fingerprint=credentials.fingerprint(secret),
            declared_tier="free",
            declared_capabilities=("tts", "sfx"),
        )

        # First sfx call hits 401 -> records sound_generation once and attaches one notice.
        with pytest.raises(MissingPermissionError) as err1:
            generate_sound_effect("door slams", cred, base_url=base_url, caps_path=caps_path)
        assert err1.value.permission == "sound_generation"
        assert err1.value.feature == "sfx"
        assert err1.value.already_recorded is False
        assert "disabled sfx" in str(getattr(err1.value, "notice", ""))
        assert calls["sfx"] == 1

        # Persisted file stores fingerprint, never the raw secret.
        raw_state = caps_path.read_text(encoding="utf-8")
        assert secret not in raw_state
        assert cred.fingerprint in raw_state
        assert "sound_generation" in raw_state

        # Second sfx call does NOT hit the server and sets already_recorded=True (no repeat notice).
        with pytest.raises(MissingPermissionError) as err2:
            generate_sound_effect("door slams", cred, base_url=base_url, caps_path=caps_path)
        assert err2.value.already_recorded is True
        assert getattr(err2.value, "notice", None) is None
        assert calls["sfx"] == 1

        # Same one-notice behavior for user_read on fetch_subscription.
        allowance1, notice1 = fetch_subscription(cred, base_url=base_url, caps_path=caps_path)
        assert allowance1 is None
        assert notice1 is not None and "user_read" in notice1
        assert calls["sub"] == 1

        allowance2, notice2 = fetch_subscription(cred, base_url=base_url, caps_path=caps_path)
        assert allowance2 is None
        assert notice2 is None
        assert calls["sub"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_elevenlabs_quota_exhaustion_falls_through_s4_chain(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    calls = {"elevenlabs": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            calls["elevenlabs"] += 1
            body = json.dumps(
                {
                    "detail": {
                        "status": "quota_exceeded",
                        "message": "This request exceeds your quota of 10000. You have 0 credits remaining.",
                    }
                }
            ).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server, base_url = _start_mock_server(Handler)
    try:
        # Also verify classify_error directly for 401 quota_exceeded.
        err = classify_error(
            401,
            b'{"detail":{"status":"quota_exceeded","message":"exceeds your quota of 10000"}}',
            {},
        )
        assert isinstance(err, QuotaExhaustedError)

        routes = catalog.load_catalog()
        orig = routes["elevenlabs:eleven-v4-turbo"]
        routes["elevenlabs:eleven-v4-turbo"] = catalog.RouteSpec(
            **{**orig.__dict__, "base_url": base_url}
        )
        monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_quota_exhausted_test_key")

        # Fall back to fixture:silence as fallback_route (no local Kokoro assets needed in unit test).
        cfg = api.default_config()
        cfg["speech"]["route"] = "elevenlabs:eleven-v4-turbo"
        cfg["speech"]["fallback_route"] = "fixture:silence"
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["play"] = False
        cfg["library"]["keep"] = "nothing"
        cfg["routing"]["zdr"] = False
        cfg["routing"]["training"] = "allow"
        cfg["keys"] = {"api.elevenlabs.io": {"tier": "free", "capabilities": ["tts"]}}

        result = pipeline.speak(
            "Hello world, testing quota fallback.",
            cfg,
            today=date(2026, 12, 19),
            route_catalog=routes,
        )
        assert calls["elevenlabs"] == 1  # QuotaExhaustedError is never retried.
        assert any("Continuing on fixture:silence: quota exhausted" in n for n in result.notices)
        assert [seg.route for seg in result.segments] == ["fixture:silence"]
        fb_events = [
            e for e in telemetry.read_events() if e.get("event") == "speech_fallback"
        ]
        assert len(fb_events) == 1
        assert fb_events[0]["from"] == "elevenlabs:eleven-v4-turbo"
        assert fb_events[0]["to"] == "fixture:silence"
        assert fb_events[0]["reason"] == "quota exhausted"
    finally:
        server.shutdown()
        server.server_close()


def test_fari_sfx_builds_request_and_refuses_without_capability(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # Request builder checks.
    path, payload = build_sound_effect_request("rain on a window", duration_seconds=1.5)
    assert path == "/sound-generation?output_format=pcm_24000"
    assert payload == {"text": "rain on a window", "duration_seconds": 1.5}

    path_auto, payload_auto = build_sound_effect_request("door slams")
    assert path_auto == "/sound-generation?output_format=pcm_24000"
    assert payload_auto == {"text": "door slams"}

    with pytest.raises(ValueError, match="--seconds"):
        build_sound_effect_request("too short", duration_seconds=0.1)

    received: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(
                {
                    "path": self.path,
                    "api_key": self.headers.get("xi-api-key"),
                    "body": body,
                }
            )
            pcm = struct.pack("<h", 800) * 24000  # 1.0s PCM
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_mock_server(Handler)
    try:
        monkeypatch.setattr("fari.adapters.elevenlabs.DEFAULT_BASE_URL", base_url)
        monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_sfx_test_key_99999")

        # 1. Refuses without sfx capability declared (0 HTTP calls).
        cfg_no_sfx = api.default_config()
        cfg_no_sfx["keys"] = {"api.elevenlabs.io": {"tier": "free", "capabilities": ["tts"]}}
        parser = cli.build_parser(tmp_path / "config.toml", cfg_no_sfx)
        args = parser.parse_args(["sfx", "door slams", "--seconds", "1.5", "--out", str(tmp_path / "a.wav")])
        with pytest.raises(PermissionError, match='declare the "sfx" capability'):
            cli.sfx_cmd(args, cfg_no_sfx)
        assert len(received) == 0

        # 2. Succeeds when sfx capability is declared, writes valid WAV, records receipt.
        cfg_sfx = api.default_config()
        cfg_sfx["keys"] = {
            "api.elevenlabs.io": {"tier": "free", "capabilities": ["tts", "sfx"]}
        }
        out_wav = tmp_path / "door.wav"
        args_ok = parser.parse_args(["sfx", "door", "slams", "--seconds", "1.5", "--out", str(out_wav), "--json"])
        assert cli.sfx_cmd(args_ok, cfg_sfx) == 0
        assert len(received) == 1
        assert received[0]["path"] == "/sound-generation?output_format=pcm_24000"
        assert received[0]["api_key"] == "sk_sfx_test_key_99999"
        assert received[0]["body"] == {"text": "door slams", "duration_seconds": 1.5}
        assert out_wav.is_file()
        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 24000
            assert wf.getnframes() == 24000
        stdout_json = json.loads(capsys.readouterr().out)["result"]
        assert stdout_json["path"] == str(out_wav)
        assert stdout_json["audio_seconds"] == pytest.approx(1.0)
        receipts = usage.read_all()
        assert receipts[-1]["stage"] == "sfx"
        assert receipts[-1]["credential_source"] == "env:ELEVENLABS_API_KEY"
    finally:
        server.shutdown()
        server.server_close()


def test_doctor_and_ui_snapshot_keys_report_capabilities_allowance_without_secrets(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    secret = "sk_doctor_super_secret_value_123"
    fp = credentials.fingerprint(secret)
    monkeypatch.setenv("ELEVENLABS_API_KEY", secret)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            assert self.path == "/user/subscription"
            assert self.headers.get("xi-api-key") == secret
            body = json.dumps(
                {
                    "tier": "free",
                    "character_count": 250,
                    "character_limit": 10000,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server, base_url = _start_mock_server(Handler)
    try:
        monkeypatch.setattr("fari.adapters.elevenlabs.DEFAULT_BASE_URL", base_url)
        # Pre-record one observed missing permission (models_read).
        credentials.record_missing_permission(
            fp,
            "models_read",
            host="api.elevenlabs.io",
            message="missing models_read",
        )
        cfg = api.default_config()
        cfg["speech"]["play"] = False
        cfg["keys"] = {
            "api.elevenlabs.io": {
                "tier": "free",
                "capabilities": ["tts", "sfx"],
            }
        }
        parser = cli.build_parser(tmp_path / "config.toml", cfg)
        args = parser.parse_args(["doctor"])
        args.config_path = tmp_path / "config.toml"
        monkeypatch.setattr(cli.synth, "interpreter", lambda _: "/usr/bin/python3")
        monkeypatch.setattr(cli.runtime, "inspect", lambda *a, **k: {"python": "3.12"})
        assert cli.doctor(args, cfg) == 0
        out = capsys.readouterr().out
        assert "key api.elevenlabs.io:" in out
        assert "tier=free" in out
        assert "capabilities=[tts, sfx]" in out
        assert "missing=[models_read]" in out
        assert "allowance=9750/10000 remaining (250 used)" in out
        assert secret not in out

        # UI snapshot keys list carries all 5 canonical API providers, no secrets, no full fingerprints.
        snap = playback.build_ui_snapshot(cfg)
        assert "keys" in snap
        providers = [item["provider"] for item in snap["keys"]]
        assert providers == ["openrouter", "gemini", "openai", "groq", "elevenlabs"]
        k = next(item for item in snap["keys"] if item["provider"] == "elevenlabs")
        assert k["host"] == "api.elevenlabs.io"
        assert k["configured"] is True
        assert k["source"] == "env:ELEVENLABS_API_KEY"
        assert k["source_kind"] == "env"
        assert k["fingerprint_short"] == fp[len("sha256:") :][:8]
        assert k["tier"] == "free"
        assert k["capabilities"] == ["tts", "sfx"]
        assert k["missing_permissions"] == ["models_read"]
        assert k["allowance"]["character_count"] == 250
        assert k["allowance"]["character_limit"] == 10000
        assert k["allowance"]["remaining"] == 9750
        snap_blob = json.dumps(snap)
        assert secret not in snap_blob
        assert fp not in snap_blob
    finally:
        server.shutdown()
        server.server_close()


def test_sound_effects_config_switch_and_key_redaction(tmp_path):
    cfg = api.default_config()
    assert cfg["speech"]["sound_effects"] is False
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[speech]\nsound_effects = true\n", encoding="utf-8")
    loaded, _ = config.load(cfg_path, environ={})
    assert loaded["speech"]["sound_effects"] is True

    # Redact ElevenLabs sk_ keys.
    redacted = status_mod.redact_message("failed with sk_1234567890abcdef1234 in header")
    assert "sk_1234567890abcdef1234" not in redacted
    assert "[REDACTED]" in redacted
