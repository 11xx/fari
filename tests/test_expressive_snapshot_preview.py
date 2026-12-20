"""Tests for the S7a UI snapshot cast contract and `fari voices preview`."""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import adapters, catalog, cli, config, credentials, ids, library, playback, policy, script, synth


def _make_fixture_run(data_home: Path, run_id: str, brief: script.DocumentBrief | None) -> str:
    env = {"XDG_DATA_HOME": str(data_home)}
    lib_root = library.default_root(env)
    reading = library.create_reading(
        lib_root,
        kind="speak",
        source="text",
        title_text="Fixture reading",
        source_text="Fixture reading",
        environ=env,
    )
    script_id = ids.new_id("script")
    sdir = reading.add_script(script_id, parent=None)
    if brief is not None:
        script.write_brief(sdir / "brief.json", brief)
    take = library.create_take(
        reading,
        script_id=script_id,
        keep="everything",
        settings={},
        synthesizer={"route": "gemini:gemini-3.8-flash-lite-tts"},
        audio_meta={"format": "opus", "bitrate": 24},
        source="text",
        title_text="Fixture reading",
    )
    take.phase("complete")
    return take.id


def test_snapshot_cast_contract_matches_decision_9(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[speech]\n'
        'route = "gemini:gemini-3.8-flash-lite-tts"\n'
        'fallback_route = "elevenlabs:eleven-v4-turbo"\n'
        'local_fallback = true\n'
        'expression = "speakers"\n\n'
        '[cast."Mara".voices]\n'
        'gemini = "Leda"\n'
        'kokoro = "bf_emma"\n\n'
        '[cast."Dr. Elena Vance".voices]\n'
        'gemini = "Sulafat"\n',
        encoding="utf-8",
    )
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    data_home = tmp_path / "data"
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_DATA_HOME": str(data_home),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }
    config.set_setting(
        "speech.expression", "directed", path=settings_file, environ=env, config_path=cfg_path
    )

    brief = script.DocumentBrief(
        kind="short fiction",
        register="calm audiobook",
        narrator="narrator",
        cast=[
            script.CastMember(name="Mara", voice_hint="female, youthful", voices={"gemini": "Leda"}),
            script.CastMember(name="narrator", is_narrator=True, voices={"gemini": "Kore"}),
            script.CastMember(name="Torin", voice_hint="male, gravelly", voices={"gemini": "Algenib"}),
        ],
        lexicon={"Oakhaven": "OAK-hay-ven"},
    )
    expected_run_id = _make_fixture_run(data_home, "20261220T010000Z-abc123", brief)

    loaded, _ = config.load(cfg_path, env)
    snap = playback.build_ui_snapshot(
        loaded,
        config_path=cfg_path,
        settings_path=settings_file,
        environ=env,
    )

    # 1. settings["speech.expression"] follows {value, origin, config_value}.
    assert snap["settings"]["speech.expression"] == {
        "value": "directed",
        "origin": "settings",
        "config_value": "speakers",
    }

    # 2. Top-level cast object shape.
    cast = snap["cast"]
    assert set(cast.keys()) == {"families", "pins", "last_reading", "summary", "expression_hints"}

    # Active families: gemini (active), elevenlabs (fallback_route), kokoro (local_fallback=true).
    by_fam = {f["id"]: f for f in cast["families"]}
    assert by_fam["gemini"]["active"] is True
    assert by_fam["elevenlabs"]["active"] is True
    assert by_fam["kokoro"]["active"] is True
    assert by_fam["openai"]["active"] is False
    assert by_fam["openrouter-qwen3"]["active"] is False
    # Active route family comes first.
    assert cast["families"][0]["id"] == "gemini"

    # Voice roster descriptions use each roster's short words.
    kokoro_voices = {v["id"]: v for v in by_fam["kokoro"]["voices"]}
    assert kokoro_voices["bf_emma"]["description"] == "British female"
    assert kokoro_voices["am_adam"]["description"] == "American male"
    gemini_voices = {v["id"]: v for v in by_fam["gemini"]["voices"]}
    assert gemini_voices["Kore"]["description"] == "Firm"
    el_voices = {v["id"]: v for v in by_fam["elevenlabs"]["voices"]}
    assert "British male" in el_voices["George"]["description"]

    # Pins.
    assert cast["pins"] == {
        "Dr. Elena Vance": {"gemini": "Sulafat"},
        "Mara": {"gemini": "Leda", "kokoro": "bf_emma"},
    }

    # last_reading: narrator sorted first, pinned_families populated.
    lr = cast["last_reading"]
    assert lr is not None
    assert lr["run_id"] == expected_run_id
    assert [s["name"] for s in lr["speakers"]] == ["narrator", "Mara", "Torin"]
    assert lr["speakers"][0] == {
        "name": "narrator",
        "is_narrator": True,
        "voices": {"gemini": "Kore"},
        "pinned_families": [],
    }
    assert lr["speakers"][1] == {
        "name": "Mara",
        "is_narrator": False,
        "voices": {"gemini": "Leda"},
        "pinned_families": ["gemini", "kokoro"],
    }
    assert lr["speakers"][2] == {
        "name": "Torin",
        "is_narrator": False,
        "voices": {"gemini": "Algenib"},
        "pinned_families": [],
    }

    # Summary matches exact format.
    assert cast["summary"]["gemini"] == "Narrator Kore, 2 pinned, others chosen per reading"
    assert cast["summary"]["kokoro"] == "Narrator Heart, 1 pinned, others chosen per reading"
    assert cast["summary"]["elevenlabs"] == "Narrator Sarah, others chosen per reading"

    # Expression hints: honest about S7a mood reading, no jargon, no em dashes or middle dots.
    hints = cast["expression_hints"]
    assert set(hints.keys()) == {"clean", "speakers", "directed"}
    for level, hint in hints.items():
        assert isinstance(hint, str) and hint.endswith(".")
        assert "\u2014" not in hint and "\u00b7" not in hint
        for jargon in ("dialect", "profile", "render key"):
            assert jargon not in hint.lower()
    assert "Gemini" in hints["directed"]
    assert "Kokoro" in hints["directed"]
    assert "plainly" in hints["directed"].lower()


def test_snapshot_last_reading_is_null_without_brief_and_respects_local_fallback_false(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[speech]\nroute = "openai:gpt-4o-mini-tts"\nlocal_fallback = false\n',
        encoding="utf-8",
    )
    data_home = tmp_path / "data"
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_DATA_HOME": str(data_home),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }
    # Latest run exists without brief.json (e.g. clean reading).
    _make_fixture_run(data_home, "20261220T010500Z-clean1", None)

    loaded, _ = config.load(cfg_path, env)
    snap = playback.build_ui_snapshot(loaded, config_path=cfg_path, environ=env)
    assert snap["cast"]["last_reading"] is None
    by_fam = {f["id"]: f for f in snap["cast"]["families"]}
    assert by_fam["openai"]["active"] is True
    assert by_fam["kokoro"]["active"] is False


def test_voices_preview_respects_zdr_and_cost_preflight(tmp_path, monkeypatch):
    # 1. ZDR refusal on non-ZDR OpenAI route.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key")
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["play"] = False
    cfg["routing"]["zdr"] = True
    cfg["keys"] = {
        "openai": {
            "tier": "paid",
            "key_fingerprint": credentials.fingerprint("sk-test-openai-key"),
        }
    }
    with pytest.raises(policy.PolicyError, match="zero data retention"):
        cli.preview_voice("openai", "coral", cfg, today=date(2026, 12, 18))

    # 2. Cost preflight refusal when max_cost_usd is too low.
    cfg_cost = copy.deepcopy(cfg)
    cfg_cost["routing"]["zdr"] = False
    cfg_cost["routing"]["max_cost_usd"] = 0.0001
    with pytest.raises(policy.CostLimitError, match="exceeds ceiling"):
        cli.preview_voice("openai", "coral", cfg_cost, today=date(2026, 12, 18))


def test_voices_preview_runs_single_ephemeral_request_for_kokoro_and_cloud(tmp_path, monkeypatch, capsys):
    # 1. Local Kokoro preview via CLI `fari voices preview kokoro bf_emma --no-play --json`.
    seen_calls: list[dict[str, Any]] = []

    class FakeSynth:
        def __init__(self, speech):
            self.voice = synth.Voice(speech["gen_voice"], 1.0, speech["gen_lang"], "cpu")
            self.use_daemon = False
            self.source = "oneshot"

        def ping(self):
            return False

        @contextmanager
        def frames(self, text, on_closer=None, *, voice=None, lang=None, speed=None, device=None):
            seen_calls.append({"text": text, "voice": voice or self.voice.voice, "lang": lang or self.voice.lang})
            yield iter((b"\x01\x00" * 4800,))

    monkeypatch.setattr(synth, "build", lambda speech, daemon: FakeSynth(speech))

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["prep"]["enabled"] = True  # Must be disabled for preview so it is strictly 1 synth request.
    parser = cli.build_parser(tmp_path / "config.toml", cfg)
    args = parser.parse_args(["voices", "preview", "kokoro", "bf_emma", "--no-play", "--json"])
    cli.apply_overrides(cfg, args)
    assert cli.voices_cmd(args, cfg) == 0
    out = json.loads(capsys.readouterr().out)["result"]
    assert out["family"] == "kokoro"
    assert out["route"] == "local:kokoro"
    assert out["voice"] == "bf_emma"
    assert len(seen_calls) == 1
    assert seen_calls[0]["voice"] == "bf_emma"
    assert seen_calls[0]["lang"] == "b"

    # 2. Cloud preview uses exactly one synthesis request when policy and cost pass.
    cloud_requests: list[adapters.SynthesisRequest] = []
    spec = catalog.load_catalog()["openrouter:gemini-3.8-flash-lite-tts"]

    class FakeCloud:
        def __init__(self):
            self.spec = spec
            self.route = spec.route
            self.sample_rate = spec.sample_rate
            self.source = "cloud:openrouter"
            self.use_daemon = False
            self.on_retry = None
            self.last_cost_usd = 0.0005

        def identity(self):
            return {"engine": "openai_speech", "provider": "openrouter", "model": spec.model, "voice": "Leda", "sample_rate": 24000}

        def privacy_claims(self):
            return {"training": "none", "retention": "zero"}

        def declared_tier(self):
            return "paid"

        def cost_basis(self):
            return "metered"

        def render_params(self):
            return {"provider": "openrouter", "output": "pcm"}

        def ping(self):
            return True

        @contextmanager
        def frames(self, request, cancel=None):
            cloud_requests.append(request)
            yield iter((b"\x01\x00" * 48000,))

    monkeypatch.setattr(adapters, "resolve", lambda c, **kw: FakeCloud())
    cloud_cfg = copy.deepcopy(config.DEFAULTS)
    cloud_cfg["speech"]["route"] = "openrouter:gemini-3.8-flash-lite-tts"
    cloud_cfg["speech"]["play"] = False
    spec_out, voice_out, res = cli.preview_voice("gemini", "Leda", cloud_cfg, today=date(2026, 12, 18))
    assert spec_out.route == "openrouter:gemini-3.8-flash-lite-tts"
    assert voice_out == "Leda"
    assert res.run_path is None
    assert len(cloud_requests) == 1
    assert cloud_requests[0].voice == "Leda"
