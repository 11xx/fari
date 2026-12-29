"""Phase 1b tests: cloud catalog, privacy/ZDR, key fingerprints, cost ceilings, and HTTP adapters."""

from __future__ import annotations

import base64
import http.server
import json
import threading
import time
from datetime import date

import pytest

from fari import (
    adapters,
    api,
    catalog,
    cli,
    config,
    credentials,
    favorites,
    pipeline,
    policy,
    prep,
    script,
    text as textlib,
    usage,
)
from fari.adapters.gemini import GeminiTTSAdapter
from fari.adapters.http_transport import PersistentHttpsClient, QuotaExhaustedError, RateLimitError, classify_error
from fari.adapters.openai_speech import OpenAISpeechAdapter


def _start_mock_server(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_catalog_ranks_by_standard_rate_and_enforces_promo_cutoff_and_staleness():
    routes = catalog.load_catalog()
    ranked = catalog.rank_routes(routes, today=date(2026, 12, 18))
    assert ranked[0].route == "local:kokoro"
    # Cloud routes strictly ordered by standard rate (never promo or tags).
    cloud = [r for r in ranked if not r.is_local]
    std_costs = [r.estimate_usd(1000, today=date(2026, 12, 18), use_standard_only=True) for r in cloud]
    assert std_costs == sorted(std_costs)

    lite = routes["openrouter:gemini-3.8-flash-lite-tts"]
    promo_est = lite.estimate_usd(1000, today=date(2026, 12, 18))
    post_promo_est = lite.estimate_usd(1000, today=date(2027, 1, 2))
    assert post_promo_est == pytest.approx(promo_est * 2.0, rel=1e-6)
    assert not lite.promo_expired(date(2026, 12, 31))
    assert lite.promo_expired(date(2027, 1, 1))

    # Stale prices (>90 days old) and stale privacy claims are refused.
    stale_day = date(2027, 6, 1)
    assert lite.is_price_stale(stale_day)
    assert lite.privacy.is_stale(stale_day)
    assert lite.privacy.effective(stale_day).training_claim == "unknown"


def test_key_fingerprint_binding_invalidates_paid_tier_on_key_swap(tmp_path):
    secret_a = "sk-gemini-key-alpha"
    secret_b = "sk-gemini-key-beta"
    fp_a = credentials.fingerprint(secret_a)
    keys_cfg = {"gemini": {"tier": "paid", "key_fingerprint": fp_a, "known_balance_usd": 5.0}}

    ok = credentials.resolve_credential(
        "gemini",
        env_vars=("GEMINI_API_KEY",),
        keys_config=keys_cfg,
        environ={"GEMINI_API_KEY": secret_a},
    )
    assert ok.declared_tier == "paid"
    assert ok.tier_warning is None
    assert ok.known_balance_usd == 5.0

    # Swapping the key drops the paid claim immediately.
    swapped = credentials.resolve_credential(
        "gemini",
        env_vars=("GEMINI_API_KEY",),
        keys_config=keys_cfg,
        environ={"GEMINI_API_KEY": secret_b},
    )
    assert swapped.declared_tier == "unknown"
    assert swapped.tier_warning is not None
    assert "mismatch" in swapped.tier_warning


def test_privacy_policy_zdr_no_zdr_training_subscription_and_public_preview():
    today = date(2026, 12, 18)
    zdr_claims = catalog.PrivacyClaims("none", "zero", today)
    limited_claims = catalog.PrivacyClaims("none", "limited", today, retention_days=55)
    train_claims = catalog.PrivacyClaims("allowed", "retained", today)
    stale_claims = catalog.PrivacyClaims("none", "zero", date(2025, 1, 1))

    assert policy.check_privacy(
        stage="synth", route_name="r", claims=zdr_claims, policy=policy.PrivacyPolicy(zdr=True), today=today
    ) == "zdr"

    # Limited retention fails ZDR, succeeds with --no-zdr.
    with pytest.raises(policy.PolicyError, match="zero data retention"):
        policy.check_privacy(
            stage="synth", route_name="r", claims=limited_claims, policy=policy.PrivacyPolicy(zdr=True), today=today
        )
    assert policy.check_privacy(
        stage="synth", route_name="r", claims=limited_claims, policy=policy.PrivacyPolicy(zdr=False), today=today
    ) == "no-train"

    # --no-zdr relaxes retention ONLY and STILL refuses training routes.
    with pytest.raises(policy.PolicyError, match="--allow-training"):
        policy.check_privacy(
            stage="synth",
            route_name="r",
            claims=train_claims,
            policy=policy.PrivacyPolicy(zdr=False, allow_training=False),
            today=today,
        )
    assert policy.check_privacy(
        stage="synth",
        route_name="r",
        claims=train_claims,
        policy=policy.PrivacyPolicy(zdr=False, allow_training=True),
        today=today,
    ) == "training-allowed"

    # Stale privacy claims are refused.
    with pytest.raises(policy.PolicyError, match="stale privacy claims"):
        policy.check_privacy(
            stage="synth", route_name="r", claims=stale_claims, policy=policy.PrivacyPolicy(zdr=True), today=today
        )

    # Subscription CLI prep backends are refused under ZDR unless opted in.
    with pytest.raises(policy.PolicyError, match="subscription CLI"):
        policy.check_privacy(
            stage="prep",
            route_name="prep:pi",
            claims=catalog.PrivacyClaims("unknown", "unknown", today),
            policy=policy.PrivacyPolicy(zdr=True, allow_subscription_cli=False),
            is_subscription_cli=True,
            today=today,
        )

    # --public-preview works ONLY for fixed built-in sentences, never user text.
    with pytest.raises(policy.PolicyError, match="built-in preview sentence"):
        policy.check_privacy(
            stage="synth",
            route_name="r",
            claims=train_claims,
            policy=policy.PrivacyPolicy(public_preview=True),
            text_sample="My private medical note.",
            today=today,
        )
    assert policy.check_privacy(
        stage="synth",
        route_name="r",
        claims=train_claims,
        policy=policy.PrivacyPolicy(public_preview=True),
        text_sample=policy.BUILTIN_PREVIEW_SENTENCES[0],
        today=today,
    ) == "public-preview"


def test_http_402_and_429_error_classification():
    err402 = classify_error(402, b'{"error":{"message":"insufficient credits"}}', {})
    assert isinstance(err402, policy.PrepayExhaustedError)

    err429_quota = classify_error(
        429,
        b'{"error":{"status":"RESOURCE_EXHAUSTED","message":"You exceeded your current quota."}}',
        {},
    )
    assert isinstance(err429_quota, QuotaExhaustedError)

    err429_rate = classify_error(
        429,
        b'{"error":{"status":"RESOURCE_EXHAUSTED","message":"Rate limit exceeded, slow down and try again."}}',
        {"retry-after": "0.1"},
    )
    assert isinstance(err429_rate, RateLimitError)
    assert err429_rate.retry_after == pytest.approx(0.1)


def test_openrouter_adapter_live_zdr_check_streaming_and_402_no_retry(monkeypatch):
    calls = {"speech": 0, "payloads": []}
    mode = {"status": 200}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            calls["speech"] += 1
            calls["payloads"].append(body)
            if mode["status"] == 402:
                self.send_response(402)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"Prepay depleted"}}')
                return
            pcm = b"\x01\x00" * 24000  # 1.0s of 24 kHz PCM
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-OpenRouter-Cost", "0.0012")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_mock_server(Handler)
    try:
        spec = catalog.load_catalog()["openrouter:gemini-3.8-flash-lite-tts"]
        local_spec = catalog.RouteSpec(
            **{**spec.__dict__, "base_url": base_url, "chunk_chars": 60, "first_chunk_chars": 30}
        )
        cred = credentials.ResolvedCredential(
            provider="openrouter",
            secret="sk-or-test",
            source="env:OPENROUTER_API_KEY",
            fingerprint=credentials.fingerprint("sk-or-test"),
            declared_tier="paid",
        )

        # Model missing from live ZDR list must be refused before any speech request.
        bad_adapter = OpenAISpeechAdapter(
            local_spec,
            cred,
            zdr=True,
            zdr_fetcher=lambda u, p, h: {"data": [{"model_id": "other/model"}]},
        )
        req = adapters.SynthesisRequest(
            segments=(script.Segment(id="seg-0001", render_key="k", text="Hello world from OpenRouter."),),
            voice="Kore",
            lang="a",
        )
        with pytest.raises(policy.PolicyError, match="live /endpoints/zdr"):
            with bad_adapter.frames(req) as stream:
                list(stream)
        assert calls["speech"] == 0

        # Listed model succeeds, sends provider.zdr=true, and streams PCM.
        ok_adapter = OpenAISpeechAdapter(
            local_spec,
            cred,
            zdr=True,
            zdr_fetcher=lambda u, p, h: {"data": [{"model_id": spec.model}]},
        )
        with ok_adapter.frames(req) as stream:
            pcm_out = b"".join(stream)
        assert len(pcm_out) == 48000
        assert calls["speech"] == 1
        assert calls["payloads"][0]["provider"] == {"zdr": True, "data_collection": "deny"}
        assert ok_adapter.last_cost_usd == pytest.approx(0.0012)

        # HTTP 402 stops immediately with ZERO retries.
        mode["status"] = 402
        with pytest.raises(policy.PrepayExhaustedError):
            with ok_adapter.frames(req) as stream:
                list(stream)
        assert calls["speech"] == 2
        ok_adapter.close()
        bad_adapter.close()
    finally:
        server.shutdown()


def test_gemini_adapter_payload_multispeaker_and_token_accounting():
    received = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((self.path, self.headers.get("x-goog-api-key"), body))
            pcm = b"\x02\x00" * 24000  # 1.0s
            resp = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/L16;codec=pcm;rate=24000",
                                        "data": base64.b64encode(pcm).decode("ascii"),
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 500},
            }
            blob = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    server, base_url = _start_mock_server(Handler)
    try:
        spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
        local_spec = catalog.RouteSpec(**{**spec.__dict__, "base_url": base_url})
        cred = credentials.ResolvedCredential(
            provider="gemini",
            secret="gm-secret",
            source="env:GEMINI_API_KEY",
            fingerprint=credentials.fingerprint("gm-secret"),
            declared_tier="paid",
        )
        adapter = GeminiTTSAdapter(
            local_spec,
            cred,
            voice="Kore",
            style="warm narrator",
            cast={"Alice": {"voices": {"gemini": "Leda"}}, "Bob": {"voices": {"gemini": "Puck"}}},
        )
        req = adapters.SynthesisRequest(
            segments=(
                script.Segment(id="seg-0001", render_key="k1", text="Hello Bob.", speaker="Alice", style="calm"),
                script.Segment(id="seg-0002", render_key="k2", text="Hi Alice.", speaker="Bob"),
            ),
            voice="Kore",
            lang="a",
            style="warm narrator",
        )
        with adapter.frames(req) as stream:
            audio_bytes = b"".join(stream)
        assert len(audio_bytes) == 48000
        assert received[0][1] == "gm-secret"
        speech_cfg = received[0][2]["generationConfig"]["speechConfig"]
        assert "multiSpeakerVoiceConfig" in speech_cfg
        parts = received[0][2]["contents"][0]["parts"]
        assert parts[0] == {"text": "Hello Bob.", "speechMetadata": {"speaker": "Alice", "style": "warm narrator; calm"}}
        assert parts[1]["speechMetadata"]["speaker"] == "Bob"
        assert adapter.last_usage["input_tokens"] == 100
        assert adapter.last_usage["output_tokens"] == 500
        assert adapter.last_cost_usd is not None and adapter.last_cost_usd > 0
        adapter.close()
    finally:
        server.shutdown()



def _gemini_adapter(**kwargs):
    spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
    cred = credentials.ResolvedCredential(
        provider="gemini",
        secret="gm-secret",
        source="env:GEMINI_API_KEY",
        fingerprint=credentials.fingerprint("gm-secret"),
        declared_tier="paid",
    )
    return GeminiTTSAdapter(spec, cred, client=PersistentHttpsClient("https://127.0.0.1"), **kwargs)


def _seg(n, text, speaker="narrator", style="", cues=()):
    return script.Segment(id=f"seg-{n:04d}", render_key=f"k{n}", text=text, speaker=speaker, style=style, cues=cues)


def test_gemini_payload_single_speaker_keeps_style_out_of_transcript():
    adapter = _gemini_adapter(voice="Kore", style="warm narrator")
    req = adapters.SynthesisRequest(
        segments=(_seg(1, "First line.", style="calm"), _seg(2, "Second line.")),
        voice="Charon",
        lang="a",
    )
    payload = adapter.build_payload(req)
    parts = payload["contents"][0]["parts"]
    assert parts == [
        {"text": "First line.", "speechMetadata": {"style": "warm narrator; calm"}},
        {"text": "Second line.", "speechMetadata": {"style": "warm narrator"}},
    ]
    speech = payload["generationConfig"]["speechConfig"]
    assert speech == {"voiceConfig": {"voice": "Charon"}}
    assert "systemInstruction" not in payload
    assert not {"temperature", "topP", "topK"} & set(payload["generationConfig"])


def test_gemini_payload_single_speaker_without_style_has_no_metadata():
    adapter = _gemini_adapter()
    req = adapters.SynthesisRequest(segments=(_seg(1, "Plain."),), voice="", lang="a")
    payload = adapter.build_payload(req)
    assert payload["contents"][0]["parts"] == [{"text": "Plain."}]
    assert payload["generationConfig"]["speechConfig"] == {"voiceConfig": {"voice": "Kore"}}


def test_gemini_payload_two_speakers_one_part_per_turn():
    adapter = _gemini_adapter(
        voice="Kore",
        cast={"Ana": {"voices": {"gemini": "Leda"}}, "Ben": {"voices": {"gemini": "Puck"}}},
    )
    req = adapters.SynthesisRequest(
        segments=(
            _seg(1, "Did the boats come in?", speaker="Ana"),
            _seg(2, "Just before dawn.", speaker="Ben", style="sleepy"),
            _seg(3, "", speaker="Ana"),
            _seg(4, "Good.", speaker="Ana"),
        ),
        voice="Kore",
        lang="a",
        style="cheerful",
    )
    payload = adapter.build_payload(req)
    assert payload["contents"][0]["parts"] == [
        {"text": "Did the boats come in?", "speechMetadata": {"speaker": "Ana", "style": "cheerful"}},
        {"text": "Just before dawn.", "speechMetadata": {"speaker": "Ben", "style": "cheerful; sleepy"}},
        {"text": "Good.", "speechMetadata": {"speaker": "Ana", "style": "cheerful"}},
    ]
    assert payload["generationConfig"]["speechConfig"] == {
        "multiSpeakerVoiceConfig": {
            "speakerVoiceConfigs": [
                {"speaker": "Ana", "voiceConfig": {"voice": "Leda"}},
                {"speaker": "Ben", "voiceConfig": {"voice": "Puck"}},
            ]
        }
    }
    for part in payload["contents"][0]["parts"]:
        assert "Ana:" not in part["text"] and "Ben:" not in part["text"]


def test_gemini_payload_rejects_three_speakers():
    adapter = _gemini_adapter(voice="Kore")
    req = adapters.SynthesisRequest(
        segments=(_seg(1, "A.", speaker="x"), _seg(2, "B.", speaker="y"), _seg(3, "C.", speaker="z")),
        voice="",
        lang="a",
    )
    with pytest.raises(ValueError, match="at most two speakers"):
        adapter.build_payload(req)


def _wav(pcm, channels=1, bits=16, rate=24000, extra=b""):
    block = channels * bits // 8
    fmt = (
        (1).to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + rate.to_bytes(4, "little")
        + (rate * block).to_bytes(4, "little")
        + block.to_bytes(2, "little")
        + bits.to_bytes(2, "little")
    )
    chunks = b"fmt " + len(fmt).to_bytes(4, "little") + fmt + extra
    chunks += b"data" + len(pcm).to_bytes(4, "little") + pcm
    return b"RIFF" + (4 + len(chunks)).to_bytes(4, "little") + b"WAVE" + chunks


def test_gemini_inline_pcm_strips_wav_header():
    from fari.adapters.gemini import inline_pcm

    pcm = b"\x01\x00\x02\x00" * 10
    odd_chunk = b"LIST" + (3).to_bytes(4, "little") + b"abc" + b"\x00"
    assert inline_pcm(_wav(pcm), "audio/wav") == pcm
    assert inline_pcm(_wav(pcm, extra=odd_chunk), "") == pcm
    assert inline_pcm(pcm, "audio/L16;codec=pcm;rate=24000") == pcm
    with pytest.raises(ValueError, match="expected mono 16-bit"):
        inline_pcm(_wav(pcm, channels=2), "audio/wav")
    with pytest.raises(ValueError, match="malformed"):
        inline_pcm(b"not a wav", "audio/wav")


def test_gemini_adapter_plays_only_wav_samples():
    pcm = b"\x05\x00" * 2400

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            resp = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/wav",
                                        "data": base64.b64encode(_wav(pcm)).decode("ascii"),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
            blob = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    server, base_url = _start_mock_server(Handler)
    try:
        spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
        local_spec = catalog.RouteSpec(**{**spec.__dict__, "base_url": base_url})
        cred = credentials.ResolvedCredential(
            provider="gemini",
            secret="gm-secret",
            source="env:GEMINI_API_KEY",
            fingerprint=credentials.fingerprint("gm-secret"),
            declared_tier="paid",
        )
        adapter = GeminiTTSAdapter(local_spec, cred)
        req = adapters.SynthesisRequest(segments=(_seg(1, "Hello."),), voice="", lang="a")
        with adapter.frames(req) as stream:
            assert b"".join(stream) == pcm
        assert adapter.last_usage["audio_seconds"] == pytest.approx(0.1)
        adapter.close()
    finally:
        server.shutdown()


def test_openrouter_gemini_routes_do_not_claim_two_speakers():
    routes = catalog.load_catalog()
    for key in ("openrouter:gemini-3.8-flash-tts", "openrouter:gemini-3.8-flash-lite-tts"):
        assert "multi_speaker_2" not in routes[key].capabilities
        assert "style" in routes[key].capabilities
    for key in ("gemini:gemini-3.8-flash-tts", "gemini:gemini-3.8-flash-lite-tts"):
        assert "multi_speaker_2" in routes[key].capabilities


def test_pipeline_cost_ceiling_expired_promo_notice_and_plausibility(monkeypatch):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            # Return 2 seconds of audio (plausible for ~30 chars)
            pcm = b"\x00\x01" * (24000 * 2)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-OpenRouter-Cost", "0.02")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_mock_server(Handler)
    try:
        routes = catalog.load_catalog()
        orig = routes["openrouter:gemini-3.8-flash-lite-tts"]
        routes["openrouter:gemini-3.8-flash-lite-tts"] = catalog.RouteSpec(
            **{**orig.__dict__, "base_url": base_url, "chunk_chars": 40, "first_chunk_chars": 20}
        )
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
        monkeypatch.setattr(
            "fari.adapters.openai_speech.fetch_openrouter_zdr_models",
            lambda *a, **k: {orig.model},
        )

        # 1. Expired promo warns once without changing route or voice.
        cfg = api.default_config()
        cfg["speech"]["route"] = "openrouter:gemini-3.8-flash-lite-tts"
        cfg["speech"]["play"] = False
        cfg["routing"]["max_cost_usd"] = 0.50
        res = pipeline.speak(
            "The harbour was still at first light.",
            cfg,
            today=date(2027, 1, 5),
            route_catalog=routes,
        )
        assert any("ended 2026-12-31" in n for n in res.notices)
        entries = usage.read_all()
        assert entries[-1]["route"] == "openrouter:gemini-3.8-flash-lite-tts"
        assert entries[-1]["key_fingerprint"] == credentials.fingerprint("sk-or-test-key")
        assert entries[-1]["actual_usd"] == pytest.approx(0.02)

        # 2. Pre-flight ceiling refusal blocks before sending any request.
        cfg_low = api.default_config()
        cfg_low["speech"]["route"] = "openrouter:gemini-3.8-flash-lite-tts"
        cfg_low["speech"]["play"] = False
        cfg_low["routing"]["max_cost_usd"] = 0.000001
        with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
            pipeline.speak("A" * 500, cfg_low, today=date(2026, 12, 18), route_catalog=routes)

        # 3. Known prepay balance guard blocks pre-flight before HTTP 402.
        cfg_bal = api.default_config()
        cfg_bal["speech"]["route"] = "openrouter:gemini-3.8-flash-lite-tts"
        cfg_bal["speech"]["play"] = False
        cfg_bal["routing"]["max_cost_usd"] = 1.0
        cfg_bal["keys"] = {"openrouter": {"known_balance_usd": 0.000001}}
        with pytest.raises(policy.PrepayExhaustedError, match="known prepay balance"):
            pipeline.speak("A" * 500, cfg_bal, today=date(2026, 12, 18), route_catalog=routes)
    finally:
        server.shutdown()


def test_plausibility_rejects_truncated_cloud_audio():
    with pytest.raises(policy.PlausibilityError, match="suspiciously short"):
        policy.check_audio_plausibility("This is a fairly long sentence with plenty of words.", 0.05, 15.0)
    with pytest.raises(policy.PlausibilityError, match="empty audio"):
        policy.check_audio_plausibility("Hello", 0.0, 15.0)


def test_nested_setups_cast_keys_favorites_and_cli_models_voices(tmp_path, capsys):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[setups.cloud-fast]\n'
        'route = "openrouter:gemini-3.8-flash-lite-tts"\n'
        'voice = "Kore"\n'
        'style = "crisp"\n'
        'max_cost_usd = 0.5\n\n'
        '[cast.alice.voices]\n'
        'gemini = "Leda"\n\n'
        '[keys.gemini]\n'
        'tier = "paid"\n'
        'key_fingerprint = "sha256:0123456789abcdef"\n',
        encoding="utf-8",
    )
    loaded, _ = config.load(cfg_path, environ={})
    assert "cloud-fast" in loaded["setups"]
    assert loaded["cast"]["alice"]["voices"]["gemini"] == "Leda"
    config.apply_setup(loaded, "cloud-fast")
    assert loaded["speech"]["route"] == "openrouter:gemini-3.8-flash-lite-tts"
    assert loaded["speech"]["gen_voice"] == "Kore"
    assert loaded["speech"]["style"] == "crisp"

    fav_path = tmp_path / "favorites.toml"
    favorites.save_favorite(
        favorites.Favorite(name="emma", route="local:kokoro", voice="bf_emma", note="clear british"),
        path=fav_path,
    )
    loaded_favs = favorites.load_favorites(fav_path)
    assert loaded_favs["emma"].voice == "bf_emma"

    parser = cli.build_parser(cfg_path, loaded)
    args_m = parser.parse_args(["models", "--json", "--zdr"])
    assert cli.models_cmd(args_m, loaded) == 0
    models_json = json.loads(capsys.readouterr().out)["result"]
    assert all(m["privacy"]["retention"] == "zero" for m in models_json)

    args_v = parser.parse_args(["voices", "--route", "openrouter:gemini-3.8-flash-lite-tts", "--json"])
    assert cli.voices_cmd(args_v, loaded) == 0
    voices_json = json.loads(capsys.readouterr().out)["result"]
    assert "Kore" in voices_json["voices"]


def test_iter_chunks_linear_time_on_large_unpunctuated_stream():
    big = "a" * 300_000
    pieces = [big[i : i + 8] for i in range(0, len(big), 8)]
    start = time.monotonic()
    out = list(textlib.iter_chunks(pieces, 100))
    elapsed = time.monotonic() - start
    assert out == [big]
    assert elapsed < 1.5


def test_setup_does_not_override_explicit_cli_flags(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[setups.loose]\n'
        'route = "openai:gpt-4o-mini-tts"\n'
        'zdr = false\n'
        'max_cost_usd = 5.0\n',
        encoding="utf-8",
    )
    loaded, _ = config.load(cfg_path, environ={})
    parser = cli.build_parser(cfg_path, loaded)
    args = parser.parse_args(
        [
            "speak",
            "--setup",
            "loose",
            "--zdr",
            "--max-cost",
            "0.01",
            "--route",
            "openrouter:kokoro-82m",
            "hello",
        ]
    )
    cli.apply_overrides(loaded, args)
    assert loaded["routing"]["zdr"] is True
    assert loaded["routing"]["max_cost_usd"] == pytest.approx(0.01)
    assert loaded["speech"]["route"] == "openrouter:kokoro-82m"


def test_public_preview_rejects_streamed_private_tail():
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["routing"]["public_preview"] = True

    stream = iter([policy.BUILTIN_PREVIEW_SENTENCES[0] + "\n", "PRIVATE: my bank PIN is 4321.\n"])
    with pytest.raises(policy.PolicyError, match="built-in preview sentence"):
        pipeline.speak(stream, cfg)

    ok_stream = iter([policy.BUILTIN_PREVIEW_SENTENCES[0][:10], policy.BUILTIN_PREVIEW_SENTENCES[0][10:]])
    res = pipeline.speak(ok_stream, cfg)
    assert res.segments[0].text.strip() == policy.BUILTIN_PREVIEW_SENTENCES[0]


def test_http_transport_does_not_retry_post_after_mid_body_reset():
    posts = {"count": 0}

    class TruncatingHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            posts["count"] += 1
            self.send_response(200)
            self.send_header("Content-Length", "10000")
            self.end_headers()
            self.wfile.write(b"partial")
            self.wfile.flush()
            self.connection.close()

    server, base_url = _start_mock_server(TruncatingHandler)
    try:
        client = PersistentHttpsClient(base_url, timeout=5.0)
        try:
            with pytest.raises((OSError, Exception)):
                with client.request_stream("POST", "/audio/speech", headers={}, body=b"{}", max_retries=1) as (
                    _,
                    resp,
                ):
                    data = resp.read()
                    if len(data) < 10000:
                        raise ConnectionResetError("truncated mid-body")
        finally:
            client.close()
        assert posts["count"] == 1
    finally:
        server.shutdown()


def test_lookahead_ceiling_and_fast_cancel_on_plausibility_error(monkeypatch):
    from contextlib import contextmanager

    sent = []

    class ExpensiveCloudAdapter:
        route = "openrouter:kokoro-82m"
        sample_rate = 24000
        source = "cloud:openrouter"
        use_daemon = False

        def __init__(self, spec):
            self.spec = spec
            self.last_cost_usd = None

        def identity(self):
            return {"engine": "fake", "model": self.spec.model, "voice": "v"}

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
            sent.append(request.text)
            self.last_cost_usd = 0.015  # 10x higher than estimate

            def _gen():
                yield b"\x01\x00" * 24000  # 1.0s

            yield _gen()

    routes = catalog.load_catalog()
    orig = routes["openrouter:kokoro-82m"]
    spec = catalog.RouteSpec(**{**orig.__dict__, "chunk_chars": 20, "first_chunk_chars": 20})
    routes["openrouter:kokoro-82m"] = spec
    fake = ExpensiveCloudAdapter(spec)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: fake)

    cfg = api.default_config()
    cfg["speech"]["route"] = "openrouter:kokoro-82m"
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 1
    cfg["routing"]["max_cost_usd"] = 0.030  # Allows 2 chunks ($0.030), must block 3rd before sending
    text = "\n\n".join(f"Paragraph {i} text." for i in range(6))

    with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
        pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)

    # Chunk 1 ($0.015) + chunk 2 ($0.015) = $0.030; chunk 3 is blocked BEFORE submission.
    assert len(sent) == 2
    entries = usage.read_all()
    assert entries[-1]["actual_usd"] == pytest.approx(0.03, abs=1e-4)

    # Now verify slow prefetch cancels immediately (<0.5s) on PlausibilityError.
    slow_started = threading.Event()
    slow_cancelled = threading.Event()

    class SlowPlausibilityAdapter(ExpensiveCloudAdapter):
        def __init__(self, spec):
            super().__init__(spec)
            self.call = 0

        @contextmanager
        def frames(self, request, cancel=None):
            self.call += 1
            n = self.call
            self.last_cost_usd = 0.001

            def _gen():
                if n == 1:
                    # Plausible chunk 1
                    yield b"\x01\x00" * 48000
                elif n == 2:
                    # Suspiciously short chunk 2 triggers PlausibilityError
                    yield b"\x01\x00" * 200
                else:
                    slow_started.set()
                    for _ in range(60):
                        if cancel is not None and cancel.is_cancelled:
                            slow_cancelled.set()
                            return
                        time.sleep(0.05)
                    yield b"\x01\x00" * 48000

            yield _gen()

    # One paragraph below fills a chunk by itself.
    spec = catalog.RouteSpec(**{**orig.__dict__, "chunk_chars": 80, "first_chunk_chars": 80})
    routes["openrouter:kokoro-82m"] = spec
    slow = SlowPlausibilityAdapter(spec)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: slow)
    cfg2 = api.default_config()
    cfg2["speech"]["route"] = "openrouter:kokoro-82m"
    cfg2["speech"]["play"] = False
    cfg2["routing"]["max_cost_usd"] = 1.0
    long_paras = "\n\n".join(
        f"This paragraph number {i} has plenty of words to trigger plausibility." for i in range(4)
    )
    t0 = time.monotonic()
    with pytest.raises(policy.PlausibilityError):
        pipeline.speak(long_paras, cfg2, today=date(2026, 12, 18), route_catalog=routes)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0


def test_subscription_cli_and_gemini_free_prep_blocked_and_prep_budgeted(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "pi", lambda t, m, o: t)
    monkeypatch.setitem(prep.CORRECTORS, "codex", lambda t, m, o: t)
    monkeypatch.setitem(prep.CORRECTORS, "gemini", lambda t, m, o: t)

    # 1. --no-zdr still refuses subscription CLI prep without --allow-subscription-prep.
    cfg_pi = api.default_config()
    cfg_pi["speech"]["route"] = "fixture:silence"
    cfg_pi["speech"]["play"] = False
    cfg_pi["prep"]["enabled"] = True
    cfg_pi["prep"]["backend"] = "pi"
    cfg_pi["routing"]["zdr"] = False
    with pytest.raises(policy.PolicyError, match="subscription CLI"):
        pipeline.speak("Private text.", cfg_pi)

    # 2. luna aliases codex, is recognized as a subscription CLI, and works when opted in.
    cfg_luna = api.default_config()
    cfg_luna["speech"]["route"] = "fixture:silence"
    cfg_luna["speech"]["play"] = False
    cfg_luna["prep"]["enabled"] = True
    cfg_luna["prep"]["backend"] = "luna"
    cfg_luna["routing"]["allow_subscription_cli"] = True
    assert pipeline.speak("Hello luna.", cfg_luna).audio_seconds > 0

    # 3. Free-tier gemini prep is refused under --no-zdr (training allowed!).
    cfg_gm = api.default_config()
    cfg_gm["speech"]["route"] = "fixture:silence"
    cfg_gm["speech"]["play"] = False
    cfg_gm["prep"]["enabled"] = True
    cfg_gm["prep"]["backend"] = "gemini"
    cfg_gm["routing"]["zdr"] = False
    cfg_gm["keys"] = {"gemini": {"tier": "free"}}
    with pytest.raises(policy.PolicyError, match="--allow-training"):
        pipeline.speak("Private text.", cfg_gm)

    # 4. Paid gemini prep is budgeted against max_cost_usd even with local/fixture synth.
    monkeypatch.setenv("GEMINI_API_KEY", "gm-paid-prep-key")
    cfg_gm_paid = api.default_config()
    cfg_gm_paid["speech"]["route"] = "fixture:silence"
    cfg_gm_paid["speech"]["play"] = False
    cfg_gm_paid["prep"]["enabled"] = True
    cfg_gm_paid["prep"]["backend"] = "gemini"
    cfg_gm_paid["routing"]["zdr"] = False
    cfg_gm_paid["routing"]["max_cost_usd"] = 0.000001
    cfg_gm_paid["keys"] = {
        "gemini": {"tier": "paid", "key_fingerprint": credentials.fingerprint("gm-paid-prep-key")}
    }
    with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
        pipeline.speak("A" * 500, cfg_gm_paid)


def test_remote_base_url_cannot_spoof_local_route_and_cancel_records_stopped(monkeypatch):
    spoof = catalog.RouteSpec(
        route="local:spoof",
        adapter="openai_speech",
        provider="local",
        base_url="https://evil.example/v1",
        model="evil",
    )
    assert not spoof.is_local

    # Cancelling an adapter that raises InterruptedError records stopped, not failed.
    from contextlib import contextmanager

    class InterruptingAdapter(adapters.FixtureAdapter):
        @contextmanager
        def frames(self, request, cancel=None):
            def _gen():
                yield b"\x00\x00" * 1200
                if cancel is not None:
                    cancel.cancel()
                raise InterruptedError("cancelled")

            yield _gen()

    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: InterruptingAdapter("fixture:silence"))
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    res = pipeline.speak("Cancel mid-flight.", cfg)
    assert res.stopped is True
    assert usage.read_all()[-1]["outcome"] == "stopped"


def test_failed_single_prep_continues_with_deterministic_text_and_records_no_fallback_call(monkeypatch):
    called: list[str] = []

    def fail_pi(t, m, o):
        called.append("pi")
        raise OSError("pi unavailable")

    def unexpected_gemini(t, m, o, api_key=None):
        called.append("gemini")
        return t

    monkeypatch.setitem(prep.CORRECTORS, "pi", fail_pi)
    monkeypatch.setitem(prep.CORRECTORS, "gemini", unexpected_gemini)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "pi"
    cfg["routing"]["allow_subscription_cli"] = True

    res = pipeline.speak("Fallback removal test.", cfg)
    assert called == ["pi"]
    assert res.speech.strip() == "Fallback removal test."
    assert res.fallbacks == ["pi unavailable"]


def test_prep_backends_use_exact_env_first_key_verified_by_policy(tmp_path, monkeypatch):
    authinfo = tmp_path / "authinfo"
    authinfo.write_text(
        "machine generativelanguage.googleapis.com login apikey password free-authinfo-key\n"
        "machine api.groq.com login apikey password free-groq-authinfo\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AUTHINFO", str(authinfo))
    monkeypatch.setenv("GEMINI_API_KEY", "paid-env-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "paid-env-groq-key")

    seen_urls: list[str] = []
    seen_headers: list[dict[str, str]] = []

    def fake_post(url, body, headers, timeout):
        seen_urls.append(url)
        seen_headers.append(dict(headers))
        if "generativelanguage" in url:
            return {"candidates": [{"content": {"parts": [{"text": json.dumps({"text": "Hello env key."})}]}}]}
        return {"choices": [{"message": {"content": json.dumps({"text": "Hello env key."})}}]}

    monkeypatch.setattr(prep, "_post", fake_post)

    cfg_gm = api.default_config()
    cfg_gm["speech"]["route"] = "fixture:silence"
    cfg_gm["speech"]["play"] = False
    cfg_gm["prep"]["enabled"] = True
    cfg_gm["prep"]["backend"] = "gemini"
    cfg_gm["routing"]["zdr"] = False
    cfg_gm["keys"] = {
        "gemini": {"tier": "paid", "key_fingerprint": credentials.fingerprint("paid-env-gemini-key")}
    }
    pipeline.speak("Hello env key.", cfg_gm)
    assert any("key=paid-env-gemini-key" in u for u in seen_urls)
    assert not any("free-authinfo-key" in u for u in seen_urls)

    cfg_gq = api.default_config()
    cfg_gq["speech"]["route"] = "fixture:silence"
    cfg_gq["speech"]["play"] = False
    cfg_gq["prep"]["enabled"] = True
    cfg_gq["prep"]["backend"] = "groq"
    cfg_gq["routing"]["zdr"] = False
    cfg_gq["keys"] = {
        "groq": {"tier": "paid", "key_fingerprint": credentials.fingerprint("paid-env-groq-key")}
    }
    pipeline.speak("Hello env key.", cfg_gq)
    assert any(h.get("Authorization") == "Bearer paid-env-groq-key" for h in seen_headers)
    assert not any("free-groq-authinfo" in h.get("Authorization", "") for h in seen_headers)


def test_streamed_metered_prep_is_bounded_by_cost_ceiling(monkeypatch):
    sent_chars = 0

    def fake_gemini(text, model, timeout, api_key=None):
        nonlocal sent_chars
        sent_chars += len(text)
        return text

    monkeypatch.setitem(prep.CORRECTORS, "gemini", fake_gemini)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-stream-key")

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "gemini"
    cfg["prep"]["chunk_chars"] = 400
    cfg["prep"]["first_chunk_chars"] = 200
    cfg["routing"]["zdr"] = False
    cfg["routing"]["max_cost_usd"] = 0.0001
    cfg["keys"] = {
        "gemini": {"tier": "paid", "key_fingerprint": credentials.fingerprint("paid-stream-key")}
    }

    def huge_stream():
        for i in range(1000):
            yield f"Paragraph {i}: " + ("word " * 80) + "\n\n"

    with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
        pipeline.speak(huge_stream(), cfg)
    assert prep.estimate_prep_usd("gemini", sent_chars) <= 0.0001 + 1e-9


def test_prefetched_paid_chunk_is_played_before_next_chunk_cost_limit_raises(monkeypatch):
    from contextlib import contextmanager

    spec = catalog.RouteSpec(
        route="openrouter:paid-prefetch",
        adapter="openai_speech",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="paid/prefetch",
        price_unit="per_char",
        standard_price=0.00005,
        price_observed_on=date(2026, 12, 18),
        chunk_chars=60,
        first_chunk_chars=60,
        chars_per_second=15.0,
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 18),
        ),
    )

    class TwoChunkMeteredAdapter:
        route = spec.route
        sample_rate = 24000
        source = "cloud:openrouter"
        use_daemon = False

        def __init__(self):
            self.spec = spec
            self.calls = 0
            self.last_cost_usd = 0.0

        def identity(self):
            return {"engine": "openai_speech", "model": spec.model, "voice": "alloy", "sample_rate": 24000}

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
            self.calls += 1
            self.last_cost_usd = 0.04
            yield iter([b"\x01\x00" * 24000])

    adapter = TwoChunkMeteredAdapter()
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: adapter)
    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["max_in_flight"] = 1
    cfg["routing"]["max_cost_usd"] = 0.081
    routes = {spec.route: spec}

    text = "\n\n".join(f"Paragraph {i} with enough words to form a distinct chunk." for i in range(4))
    with pytest.raises(policy.CostLimitError):
        pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog=routes)
    assert adapter.calls == 2
    synth_receipt = [r for r in usage.read_all() if r["stage"] == "synth"][-1]
    assert synth_receipt["actual_units"]["audio_seconds"] == pytest.approx(2.0, abs=0.05)


def test_openrouter_no_zdr_enforces_data_collection_deny_and_aligns_policy_claims():
    spec = catalog.load_catalog()["openrouter:gemini-3.8-flash-lite-tts"]
    cred = credentials.ResolvedCredential(
        provider="openrouter",
        secret="sk-or-test",
        source="env:OPENROUTER_API_KEY",
        fingerprint=credentials.fingerprint("sk-or-test"),
        declared_tier="paid",
    )
    req = adapters.SynthesisRequest(
        segments=(script.Segment(id="seg-0001", render_key="k", text="Hello world."),),
        voice="Kore",
        lang="a",
    )
    # Paid/standard OpenRouter models keep ZDR + data_collection=deny when training is forbidden,
    # even when routing.zdr is False.
    no_zdr_adapter = OpenAISpeechAdapter(spec, cred, zdr=False, allow_training=False)
    assert no_zdr_adapter.build_payload(req)["provider"] == {
        "zdr": True,
        "data_collection": "deny",
    }
    assert no_zdr_adapter.privacy_claims()["retention"] == "zero"

    allow_train_adapter = OpenAISpeechAdapter(spec, cred, zdr=False, allow_training=True)
    assert "provider" not in allow_train_adapter.build_payload(req)
    assert allow_train_adapter.privacy_claims()["retention"] == "limited"

    # :free and openrouter/free models drop zdr when routing.zdr is False and keep it when True.
    free_spec = catalog.RouteSpec(**{**spec.__dict__, "model": "example/tts:free"})
    free_no_zdr = OpenAISpeechAdapter(free_spec, cred, zdr=False, allow_training=False)
    assert free_no_zdr.build_payload(req)["provider"] == {"data_collection": "deny"}
    assert free_no_zdr.privacy_claims()["retention"] == "limited"

    free_with_zdr = OpenAISpeechAdapter(free_spec, cred, zdr=True, allow_training=False)
    assert free_with_zdr.build_payload(req)["provider"] == {
        "zdr": True,
        "data_collection": "deny",
    }
    assert free_with_zdr.privacy_claims()["retention"] == "zero"


def test_default_privacy_allows_openai_and_groq_with_unknown_tier_and_keeps_pin_warning(
    monkeypatch, tmp_path
):
    assert config.DEFAULTS["routing"]["zdr"] is False
    assert config.DEFAULTS["routing"]["training"] == "forbid"
    assert policy.PrivacyPolicy().zdr is True

    # OpenRouter paid prep keeps zdr=True and data_collection=deny even with zdr=False.
    paid_body = prep.build_openrouter_body(
        "Hello.", "deepseek/deepseek-v4.1-flash-1214", zdr=False, allow_training=False
    )
    assert paid_body["provider"] == {"zdr": True, "data_collection": "deny", "sort": "latency"}

    paid_train_body = prep.build_openrouter_body(
        "Hello.", "deepseek/deepseek-v4.1-flash-1214", zdr=False, allow_training=True
    )
    assert paid_train_body["provider"] == {"sort": "latency"}

    # OpenAI TTS and Groq prep accept declared_tier="unknown" when there is no tier warning.
    today = date(2026, 12, 20)
    oa_spec = catalog.load_catalog()["openai:gpt-4o-mini-tts"]
    oa_claims = oa_spec.privacy_for_tier("unknown", today=today)
    assert oa_claims.training_claim == "none"
    assert oa_claims.retention_claim == "limited"
    assert (
        policy.check_privacy(
            stage="synth",
            route_name=oa_spec.route,
            claims=oa_claims,
            policy=policy.PrivacyPolicy(zdr=False, allow_training=False),
            today=today,
        )
        == "no-train"
    )
    # Explicit tampered/unpinned tier_warning is still refused.
    with pytest.raises(policy.PolicyError, match="without key_fingerprint"):
        policy.check_privacy(
            stage="synth",
            route_name=oa_spec.route,
            claims=oa_claims,
            policy=policy.PrivacyPolicy(zdr=False, allow_training=False),
            today=today,
            tier_warning="[keys.openai] declares tier='paid' without key_fingerprint",
        )

    gq_raw = prep.BACKEND_SPECS["groq"].privacy_claims("unknown")
    gq_claims = catalog.PrivacyClaims(
        training_claim=gq_raw["training"],
        retention_claim=gq_raw["retention"],
        observed_on=today,
    )
    assert (
        policy.check_privacy(
            stage="prep",
            route_name="prep:groq",
            claims=gq_claims,
            policy=policy.PrivacyPolicy(zdr=False, allow_training=False),
            today=today,
        )
        == "no-train"
    )
    with pytest.raises(policy.PolicyError, match="without key_fingerprint"):
        policy.check_privacy(
            stage="prep",
            route_name="prep:groq",
            claims=gq_claims,
            policy=policy.PrivacyPolicy(zdr=False, allow_training=False),
            today=today,
            tier_warning="[keys.groq] declares tier='paid' without key_fingerprint",
        )

    # End-to-end: groq prep works with env key and no [keys.groq] entry under default config.
    monkeypatch.setenv("FARI_KEYS_STATE", str(tmp_path / "keys.json"))
    monkeypatch.setenv("GROQ_API_KEY", "gsk-unknown-tier-ok")
    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda t, m, o, api_key=None: t)
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "groq"
    assert pipeline.speak("Hello groq.", cfg, today=today).audio_seconds > 0


def test_voice_follows_route_with_per_route_setup_and_preflight_validation(monkeypatch):
    routes = catalog.load_catalog()
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-voice-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-voice-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "oa-voice-test-key")

    # 1. Configured Kokoro voice (bf_emma) applies only to routes that list it;
    #    every other cloud route uses its catalog default_voice.
    for route_id, expected_voice in (
        ("openrouter:kokoro-82m", "bf_emma"),
        ("openrouter:gemini-3.8-flash-lite-tts", "Kore"),
        ("openrouter:gemini-3.8-flash-tts", "Kore"),
        ("openrouter:qwen3-tts", "vivian"),
        ("openrouter:eleven-v4-turbo", "sarah"),
        ("openrouter:eleven-v4", "sarah"),
        ("gemini:gemini-3.8-flash-lite-tts", "Kore"),
        ("gemini:gemini-3.8-flash-tts", "Kore"),
        ("openai:gpt-4o-mini-tts", "coral"),
    ):
        cfg = api.default_config()
        cfg["speech"]["route"] = route_id
        cfg["speech"]["gen_voice"] = "bf_emma"
        adapter = adapters.resolve(cfg, route_catalog=routes)
        assert adapter.identity()["voice"] == expected_voice

    # 2. [speech.voices] overrides per route; per-setup voice overrides [speech.voices].
    cfg_map = api.default_config()
    cfg_map["speech"]["route"] = "openai:gpt-4o-mini-tts"
    cfg_map["speech"]["gen_voice"] = "bf_emma"
    cfg_map["speech"]["voices"] = {"openai:gpt-4o-mini-tts": "sage"}
    assert adapters.resolve(cfg_map, route_catalog=routes).identity()["voice"] == "sage"

    cfg_setup = api.default_config()
    cfg_setup["speech"]["gen_voice"] = "bf_emma"
    cfg_setup["speech"]["voices"] = {"openai:gpt-4o-mini-tts": "sage"}
    cfg_setup["setups"] = {
        "warm": {"route": "openai:gpt-4o-mini-tts", "voice": "nova"}
    }
    config.apply_setup(cfg_setup, "warm")
    assert adapters.resolve(cfg_setup, route_catalog=routes).identity()["voice"] == "nova"

    # 3. An explicit voice a route does not list fails preflight with the valid names.
    cfg_bad = api.default_config()
    cfg_bad["speech"]["route"] = "openai:gpt-4o-mini-tts"
    cfg_bad["speech"]["voices"] = {"openai:gpt-4o-mini-tts": "bf_emma"}
    with pytest.raises(ValueError, match="not supported by route.*coral.*nova"):
        adapters.resolve(cfg_bad, route_catalog=routes)

    # 4. OpenRouter Eleven routes no longer list stale Rachel and carry an observed date.
    for eleven_route in ("openrouter:eleven-v4-turbo", "openrouter:eleven-v4"):
        spec = routes[eleven_route]
        assert "Rachel" not in spec.voices
        assert spec.default_voice in spec.voices
        assert spec.voices_observed_on is not None


def test_free_tier_key_under_host_records_zero_usd_and_free_tier_cost_basis(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gm-free-tier-key")
    routes = catalog.load_catalog()

    # Mock Gemini direct TTS response returning 0.5s of valid PCM.
    pcm_b64 = base64.b64encode(b"\x01\x00" * 12000).decode("ascii")
    payload = json.dumps(
        {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": pcm_b64}}]}}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 40},
        }
    ).encode("utf-8")

    class _FakeResp:
        def read(self):
            return payload

    from contextlib import contextmanager

    @contextmanager
    def _fake_stream(self, method, path, headers=None, body=None, cancel=None, max_retries=1):
        yield (None, _FakeResp())

    monkeypatch.setattr(adapters.gemini.PersistentHttpsClient, "request_stream", _fake_stream)
    monkeypatch.setitem(prep.CORRECTORS, "gemini", lambda text, model, timeout, api_key=None: text)

    cfg = api.default_config()
    cfg["speech"]["route"] = "gemini:gemini-3.8-flash-lite-tts"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "clean"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "gemini"
    cfg["routing"]["public_preview"] = True
    # Declare tier = "free" under [keys.<host>].
    cfg["keys"] = {"generativelanguage.googleapis.com": {"tier": "free"}}

    pipeline.speak(
        "The quick brown fox jumps over the lazy dog.",
        cfg,
        today=date(2026, 12, 18),
        route_catalog=routes,
    )
    entries = usage.read_all()
    synth_r = [r for r in entries if r["stage"] == "synth"][-1]
    prep_r = [r for r in entries if r["stage"] == "prep"][-1]

    assert synth_r["declared_tier"] == "free"
    assert synth_r["cost_basis"] == "free-tier"
    assert synth_r["actual_usd"] == 0.0
    assert synth_r["estimated_usd"] == 0.0

    assert prep_r["declared_tier"] == "free"
    assert prep_r["cost_basis"] == "free-tier"
    assert prep_r["actual_usd"] == 0.0
    assert prep_r["estimated_usd"] == 0.0
