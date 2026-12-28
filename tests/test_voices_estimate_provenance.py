"""Tests for Slice 8: voice variety, accents, cast CLI, estimate, and provenance."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tomllib

import pytest

from fari import (
    adapters,
    batch,
    casting,
    catalog,
    config,
    credentials,
    estimate,
    export as export_mod,
    library,
    pipeline,
    prep,
    provenance,
    script,
)
from fari.adapters.contract import SynthesisRequest
from fari.adapters.openai_speech import OpenAISpeechAdapter
from fari.adapters.gemini import GeminiTTSAdapter


def _isolated_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["XDG_STATE_HOME"] = str(tmp_path / "state")
    env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    env["FARI_SETTINGS"] = str(tmp_path / "state" / "fari" / "settings.toml")
    env["FARI_ROOT"] = str(tmp_path / "library")
    for key in list(env):
        if key.startswith("FARI_") and key not in {"FARI_SETTINGS", "FARI_ROOT"}:
            env.pop(key, None)
    env.update(extra)
    return env


def _run_fari(args: list[str], *, env: dict[str, str], stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "fari", *args],
        input=stdin,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _write_cfg(tmp_path: Path, content: str = "") -> Path:
    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(content, encoding="utf-8")
    return cfg_path


def _make_take_with_audio(
    root: Path,
    *,
    text: str = "Hello world from Slice 8 provenance test.",
    route: str = "local:kokoro",
    voice: str = "bf_emma",
    cast: dict[str, dict[str, str]] | None = None,
    speech_fallbacks: list[dict[str, object]] | None = None,
    usage_totals: dict[str, object] | None = None,
    preparation: list[dict[str, object]] | None = None,
    prep_entry: str = "",
    prep_fallback_used: bool = False,
    settings_override: dict[str, object] | None = None,
) -> library.Take:
    library.init_root(root)
    reading = library.create_reading(
        root,
        kind="speak",
        source="text",
        title_text=library.title(text),
        source_text=text,
    )
    script_id = "script_01jk0000000000000000000001"
    reading.add_script(script_id)
    sample_rate = 24000
    pcm = (b"\x00\x10\x00\xf0" * 3000)  # 12000 bytes = 6000 samples = 0.25s
    loaded_cat = catalog.load_catalog()
    spec = loaded_cat.get(route)
    settings = {
        "chunks": 1,
        "prep": {"enabled": bool(preparation), "backend": "none", "model": "", "entry": prep_entry},
        "speech": {"route": route, "gen_voice": voice, "expression": "directed"},
        "routing": {"zdr": True, "training": "forbid"},
        "library": {"keep": "everything", "opus_bitrate": 24},
        "logs": {"keep": True},
    }
    if settings_override:
        for k, v in settings_override.items():
            settings[k] = v
    take = library.create_take(
        reading,
        script_id=script_id,
        keep="everything",
        settings=settings,
        synthesizer={
            "engine": spec.adapter if spec else "unknown",
            "route": route,
            "provider": spec.provider if spec else "unknown",
            "model": (f"{spec.model}@{spec.model_revision}" if (spec and spec.model_revision) else (spec.model if spec else route)),
            "voice": voice,
            "sample_rate": sample_rate,
        },
        audio_meta={"format": "wav"},
        source="text",
        title_text=library.title(text),
        cast=cast or {"narrator": {"family": casting.route_family(spec) if spec else "kokoro", "voice": voice}},
    )
    import wave

    wav_path = take.path / "audio.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    (take.path / "speech.txt").write_text(text + "\n", encoding="utf-8")
    (take.path / "timeline.jsonl").write_text(
        json.dumps(
            {
                "schema": "fari/timeline-1",
                "segment_id": "seg-0001",
                "render_key": "sha256:" + "a" * 64,
                "sample_rate": sample_rate,
                "start_sample": 0,
                "end_sample": 6000,
                "start_seconds": 0.0,
                "end_seconds": 0.25,
                "speaker": "narrator",
                "kind": "narration",
                "text": text,
                "route": route,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    take.artifact("audio", "audio.wav")
    take.artifact("speech", "speech.txt")
    take.artifact("timeline", "timeline.jsonl")
    take.phase(
        "complete",
        completed_at="2026-12-20T18:00:00Z",
        audio_seconds=0.25,
        segments=[{"id": "seg-0001", "route": route, "cached": True}],
        speech_fallbacks=speech_fallbacks or [],
        usage=usage_totals or {"synth_usd": 0.0, "prep_usd": 0.0, "total_usd": 0.0, "chars": len(text)},
        preparation=preparation or [],
        prep_entry=prep_entry,
        prep_fallback_used=prep_fallback_used,
    )
    take.link_latest()
    return take


# ---------------------------------------------------------------------------
# 1. Voice variety chooser and accent matching / fallback
# ---------------------------------------------------------------------------


def test_voice_variety_off_rotate_random_and_accent_filter(tmp_path):
    roster = ["af_heart", "af_bella", "bf_alice", "bf_emma", "bm_george"]

    # Off mode leaves voice untouched.
    picked, notices = casting.pick_variety_voice(roster, family="kokoro", mode="off")
    assert picked == ""
    assert notices == []

    # Rotate cycles strictly through matching British voices without immediate repeats.
    state_file = tmp_path / "variety.json"
    v1, n1 = casting.pick_variety_voice(roster, family="kokoro", mode="rotate", last_voice="", accent="UK")
    assert v1 == "bf_alice"
    assert n1 == []
    v2, _ = casting.pick_variety_voice(roster, family="kokoro", mode="rotate", last_voice=v1, accent="british")
    assert v2 == "bf_emma"
    v3, _ = casting.pick_variety_voice(roster, family="kokoro", mode="rotate", last_voice=v2, accent="british")
    assert v3 == "bm_george"
    v4, _ = casting.pick_variety_voice(roster, family="kokoro", mode="rotate", last_voice=v3, accent="british")
    assert v4 == "bf_alice"

    # Random avoids repeating last_voice whenever >1 candidate matches.
    rng = random.Random(42)
    prev = "bf_alice"
    for _ in range(12):
        nxt, nxt_notices = casting.pick_variety_voice(
            roster, family="kokoro", mode="random", last_voice=prev, accent="british", rng=rng
        )
        assert nxt in {"bf_alice", "bf_emma", "bm_george"}
        assert nxt != prev
        assert nxt_notices == []
        prev = nxt

    # Unmatched accent gracefully falls back to full roster with a notice.
    fallback_v, fb_notices = casting.pick_variety_voice(
        roster, family="kokoro", mode="rotate", last_voice="af_heart", accent="irish"
    )
    assert fallback_v == "af_bella"
    assert any("irish" in msg and "full roster" in msg for msg in fb_notices)

    # State file round-trip stays isolated.
    casting.save_last_voice("local:kokoro", "bf_emma", path=state_file)
    assert casting.load_last_voice("local:kokoro", path=state_file) == "bf_emma"


def test_accent_metadata_across_rosters_and_runcaster_fallback():
    # Kokoro American vs British prefix annotation.
    assert casting.describe_voice("kokoro", "af_heart").accent == "american"
    assert casting.describe_voice("kokoro", "bf_emma").accent == "british"
    assert casting.describe_voice("kokoro", "bm_george").accent == "british"

    # ElevenLabs and OpenAI accents derived from voice metadata.
    assert casting.describe_voice("elevenlabs", "George").accent == "british"
    assert casting.describe_voice("elevenlabs", "Charlie").accent == "australian"
    assert casting.describe_voice("openai", "fable").accent == "british"
    assert casting.describe_voice("openai", "alloy").accent == "neutral"

    # RunCaster honors per-character accent over scene accent.
    el_spec = catalog.load_catalog()["elevenlabs:eleven-v4-turbo"]
    caster = casting.RunCaster(
        family="elevenlabs",
        narrator_voice="Sarah",
        roster=el_spec.voices,
        pins={"Mate": {"accent": "australian"}},
        spec=el_spec,
        accent="british",
    )
    mate_voice = caster.assign("Mate")
    assert mate_voice == "Charlie"
    assert caster.accent_for("Mate") == "australian"

    lady_voice = caster.assign("Lady")
    assert casting.describe_voice("elevenlabs", lady_voice).accent == "british"
    assert caster.accent_for("Lady") == "british"

    # Direct Gemini casts from the library voices that have the accent.
    gem_spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
    gem_caster = casting.RunCaster(
        family="gemini",
        narrator_voice="Kore",
        roster=gem_spec.voices,
        spec=gem_spec,
        accent="scottish",
    )
    picked = gem_caster.assign("Callum")
    assert casting.describe_voice("gemini", picked).accent == "scottish"
    assert gem_caster.notices == []


def test_pipeline_forwards_accent_direction_on_cloud_routes_and_selects_kokoro_accent(tmp_path, monkeypatch):
    # OpenAI speech receives accent direction in instructions.
    openai_spec = catalog.load_catalog()["openai:gpt-4o-mini-tts"]
    cred = credentials.ResolvedCredential(
        provider="openai",
        secret="sk-test",
        source="env:OPENAI_API_KEY",
        fingerprint="sha256:test",
        declared_tier="paid",
    )
    oa = OpenAISpeechAdapter(openai_spec, cred, voice="coral", style="calm")
    seg_style = casting.compose_accent_style("calm", "british")
    req = SynthesisRequest(
        segments=(script.Segment(id="seg-0001", render_key="rk", text="Good morning.", style=seg_style),),
        voice="coral",
        lang="a",
        style=seg_style,
    )
    oa_payload = oa.build_payload(req)
    assert "british accent" in oa_payload["instructions"].lower()

    # Gemini receives accent direction in speechMetadata.style.
    gem_spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
    gem = GeminiTTSAdapter(gem_spec, cred, voice="Kore", style="warm")
    gem_payload = gem.build_payload(req)
    part_style = gem_payload["contents"][0]["parts"][0]["speechMetadata"]["style"].lower()
    assert "british accent" in part_style

    # Pipeline with local:kokoro picks matching British voice and sets accent on frozen cast.
    proj = tmp_path / "accent-proj"
    library.init_root(proj)
    captured_voices: list[str] = []

    class DummyKokoro(adapters.FixtureAdapter):
        def __init__(self, voice_name: str) -> None:
            super().__init__("fixture:silence")
            self.route = "local:kokoro"
            self._voice = voice_name

        def identity(self):
            return {
                "engine": "kokoro-onnx",
                "route": "local:kokoro",
                "model": "onnx-community/Kokoro-82M-v1.0-ONNX@v1.0",
                "voice": self._voice,
                "lang": casting.kokoro_lang_for_voice(self._voice, "a"),
                "gen_speed": 1.0,
            }

        @contextmanager
        def frames(self, request, cancel=None):
            captured_voices.append(request.voice or self._voice)
            yield iter([b"\x01\x00" * 1200])

    monkeypatch.setattr(
        casting,
        "available_roster",
        lambda spec, **kw: ["af_heart", "bf_alice", "bf_emma"],
    )
    monkeypatch.setattr(
        adapters,
        "resolve",
        lambda cfg, **kw: DummyKokoro(str(cfg["speech"]["gen_voice"])),
    )

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "local:kokoro"
    cfg["speech"]["accent"] = "british"
    cfg["speech"]["play"] = False
    cfg["speech"]["voices"] = {}
    res = pipeline.speak("Tea at four.", cfg, root=proj)
    assert captured_voices == ["bf_alice"]
    take_doc = json.loads((res.run_path / "take.json").read_text(encoding="utf-8"))
    assert take_doc["cast"]["narrator"]["voice"] == "bf_alice"
    assert take_doc["cast"]["narrator"]["accent"] == "british"
    assert (res.run_path / "provenance.json").is_file()
    assert take_doc["artifacts"]["provenance"] == "provenance.json"


# ---------------------------------------------------------------------------
# 2. fari cast CLI + cast.toml round-trip + batch.py honoring cast.toml
# ---------------------------------------------------------------------------


def test_cast_cli_round_trip_validation_and_voices(tmp_path):
    cfg_path = _write_cfg(tmp_path)
    proj = tmp_path / "novel"
    library.init_root(proj)
    env = _isolated_env(tmp_path)

    # Set speaker with voice pin, accent, style, and route.
    r_set = _run_fari(
        [
            "--config", str(cfg_path),
            "cast", "set", "Lady Eleanor",
            "--family", "kokoro",
            "--voice", "bf_emma",
            "--accent", "UK",
            "--style", "dry, composed",
            "--route", "local:kokoro",
            "--root", str(proj),
            "--json",
        ],
        env=env,
    )
    assert r_set.returncode == 0, r_set.stderr
    set_doc = json.loads(r_set.stdout)
    assert set_doc["ok"] is True
    assert set_doc["result"]["entry"] == {
        "voices": {"kokoro": "bf_emma"},
        "accent": "british",
        "style": "dry, composed",
        "route": "local:kokoro",
    }

    # Add a second family pin without clobbering existing fields.
    r_set2 = _run_fari(
        [
            "--config", str(cfg_path),
            "cast", "set", "Lady Eleanor",
            "--family", "gemini",
            "--voice", "Leda",
            "--root", str(proj),
            "--json",
        ],
        env=env,
    )
    assert r_set2.returncode == 0, r_set2.stderr

    # cast.toml parses cleanly with TOML stdlib.
    raw_toml = tomllib.loads((proj / "cast.toml").read_text(encoding="utf-8"))
    assert raw_toml["cast"]["Lady Eleanor"]["accent"] == "british"
    assert raw_toml["cast"]["Lady Eleanor"]["voices"] == {"gemini": "Leda", "kokoro": "bf_emma"}

    # Invalid voice for family fails cleanly.
    r_bad = _run_fari(
        [
            "--config", str(cfg_path),
            "cast", "set", "Ghost",
            "--family", "kokoro",
            "--voice", "not_a_real_voice",
            "--root", str(proj),
            "--json",
        ],
        env=env,
    )
    assert r_bad.returncode == 2
    assert json.loads(r_bad.stdout)["ok"] is False

    # list shows project and effective merged cast pins.
    r_list = _run_fari(
        ["--config", str(cfg_path), "cast", "list", "--root", str(proj), "--json"],
        env=env,
    )
    assert r_list.returncode == 0, r_list.stderr
    list_doc = json.loads(r_list.stdout)["result"]
    assert "Lady Eleanor" in list_doc["project"]
    assert list_doc["effective"]["Lady Eleanor"]["voices"] == {"gemini": "Leda", "kokoro": "bf_emma"}

    # unset one family keeps other fields intact.
    r_unset_fam = _run_fari(
        [
            "--config", str(cfg_path),
            "cast", "unset", "Lady Eleanor",
            "--family", "gemini",
            "--root", str(proj),
            "--json",
        ],
        env=env,
    )
    assert r_unset_fam.returncode == 0, r_unset_fam.stderr
    assert library.load_project_cast(proj)["Lady Eleanor"]["voices"] == {"kokoro": "bf_emma"}

    # unset whole speaker cleans up cast.toml.
    r_unset_all = _run_fari(
        [
            "--config", str(cfg_path),
            "cast", "unset", "Lady Eleanor",
            "--root", str(proj),
            "--json",
        ],
        env=env,
    )
    assert r_unset_all.returncode == 0, r_unset_all.stderr
    assert library.load_project_cast(proj) == {}
    assert not (proj / "cast.toml").exists()

    # voices filters catalog roster by accent.
    r_voices = _run_fari(
        ["--config", str(cfg_path), "cast", "voices", "--route", "local:kokoro", "--accent", "british", "--json"],
        env=env,
    )
    assert r_voices.returncode == 0, r_voices.stderr
    v_list = json.loads(r_voices.stdout)["result"]["voices"]
    assert v_list
    assert all(v["accent"] == "british" for v in v_list)
    assert any(v["id"] == "bf_emma" for v in v_list)


def test_batch_submit_honors_project_cast_toml(tmp_path, monkeypatch):
    proj = tmp_path / "batch-proj"
    library.init_root(proj)
    library.save_project_cast(
        proj,
        {
            "narrator": {
                "voices": {"gemini": "Sulafat"},
                "accent": "british",
                "style": "measured narration",
            }
        },
    )

    class FakeBatchAdapter:
        def submit(self, job, segments):
            return "batches/test-123"

        def poll(self, job):
            raise AssertionError("unused")

        def cancel(self, job):
            pass

    fake_cred = credentials.ResolvedCredential(
        provider="gemini",
        secret="gem-test",
        source="env:GEMINI_API_KEY",
        fingerprint="sha256:gem",
        declared_tier="paid",
    )
    monkeypatch.setattr(credentials, "resolve_credential", lambda *a, **k: fake_cred)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "gemini:gemini-3.8-flash-lite-tts"
    cfg["routing"]["zdr"] = False
    cfg["routing"]["batch_retention"] = "allow"
    cfg["routing"]["max_cost_usd"] = 1.0
    cfg["logs"]["keep"] = False

    job = batch.submit_job(
        "The evening fog drifted over the Thames.",
        cfg,
        root=proj,
        today=date(2026, 12, 20),
        adapter_factory=lambda spec, cred, c: FakeBatchAdapter(),
    )
    assert job.voice == "Sulafat"
    assert "measured narration" in job.style
    assert job.style == "measured narration"
    assert {seg.language_code for seg in job.segments} == {"en-GB"}
    take_doc = json.loads((Path(job.run_path) / "take.json").read_text(encoding="utf-8"))
    assert take_doc["cast"]["narrator"] == {
        "family": "gemini",
        "voice": "Sulafat",
        "accent": "british",
    }


# ---------------------------------------------------------------------------
# 3. Cost and time estimator (fari.estimate/1)
# ---------------------------------------------------------------------------


def test_estimate_cli_text_file_ref_cloud_budget_and_zdr_warnings(tmp_path):
    cfg_path = _write_cfg(tmp_path)
    proj = tmp_path / "est-proj"
    env = _isolated_env(tmp_path)

    # Local plain text estimate.
    r_local = _run_fari(
        ["--config", str(cfg_path), "estimate", "Hello world this is a test.", "--json"],
        env=env,
    )
    assert r_local.returncode == 0, r_local.stderr
    doc_local = json.loads(r_local.stdout)["result"]
    assert doc_local["schema"] == "fari.estimate/1"
    assert doc_local["route"] == "local:kokoro"
    assert doc_local["cost_basis"] == "local"
    assert doc_local["estimated_total_usd"] == 0.0
    assert doc_local["within_budget"] is True
    assert doc_local["estimated_audio_seconds"] > 0.0
    assert doc_local["estimated_wall_seconds"] > 0.0
    assert doc_local["words"] == 6

    # Metered cloud route over budget reports within_budget=False.
    text_file = tmp_path / "chapter.txt"
    text_file.write_text("Once upon a time in London. " * 400, encoding="utf-8")
    r_cloud = _run_fari(
        [
            "--config", str(cfg_path),
            "estimate",
            "-i", str(text_file),
            "--route", "openrouter:eleven-v4",
            "--max-cost", "0.01",
            "--json",
        ],
        env=env,
    )
    assert r_cloud.returncode == 0, r_cloud.stderr
    doc_cloud = json.loads(r_cloud.stdout)["result"]
    assert doc_cloud["cost_basis"] == "metered"
    assert doc_cloud["estimated_synth_usd"] > 0.01
    assert doc_cloud["within_budget"] is False
    assert doc_cloud["warnings"]

    # Non-ZDR route passes by default (zdr=false, training=forbid), and warns when zdr=true.
    cfg = copy.deepcopy(config.DEFAULTS)
    doc_default = estimate.estimate_text(
        "Private note.",
        cfg,
        route="elevenlabs:eleven-v4",
        declared_tier="paid",
        today=date(2026, 12, 20),
    )
    assert not any("zero data retention" in w.lower() for w in doc_default["warnings"])

    cfg_zdr = copy.deepcopy(config.DEFAULTS)
    cfg_zdr["routing"]["zdr"] = True
    doc_zdr = estimate.estimate_text(
        "Private note.",
        cfg_zdr,
        route="elevenlabs:eleven-v4",
        declared_tier="paid",
        today=date(2026, 12, 20),
    )
    assert any("zero data retention" in w.lower() for w in doc_zdr["warnings"])

    # --ref estimates an existing take.
    take = _make_take_with_audio(proj, text="Recorded script paragraph for estimation.")
    r_ref = _run_fari(
        ["--config", str(cfg_path), "estimate", "--ref", take.id, "--root", str(proj), "--json"],
        env=env,
    )
    assert r_ref.returncode == 0, r_ref.stderr
    doc_ref = json.loads(r_ref.stdout)["result"]
    assert doc_ref["chars"] == len("Recorded script paragraph for estimation.")
    assert doc_ref["segments"] == 1

    # Stdin (-) input works cleanly.
    stdin_text = "Short reading piped via stdin."
    r_stdin = _run_fari(
        ["--config", str(cfg_path), "estimate", "-i", "-", "--json"],
        env=env,
        stdin=stdin_text,
    )
    assert r_stdin.returncode == 0, r_stdin.stderr
    doc_stdin = json.loads(r_stdin.stdout)["result"]
    assert doc_stdin["chars"] == len(stdin_text)


# ---------------------------------------------------------------------------
# 4. Full provenance record (fari.provenance/1) & export --embed-provenance
# ---------------------------------------------------------------------------


def test_provenance_builder_cli_and_timing_sources(tmp_path):
    cfg_path = _write_cfg(tmp_path)
    proj = tmp_path / "prov-proj"
    env = _isolated_env(tmp_path)
    secret_text = "Confidential draft text that must not leak by default."
    take = _make_take_with_audio(
        proj,
        text=secret_text,
        route="openrouter:eleven-v4-turbo",
        voice="George",
        cast={"narrator": {"family": "elevenlabs", "voice": "George", "accent": "british"}},
        speech_fallbacks=[{"from": "openrouter:eleven-v4-turbo", "to": "local:kokoro", "reason": "timeout", "chunk_index": 1}],
        usage_totals={"synth_usd": 0.002, "prep_usd": 0.0005, "total_usd": 0.0025, "chars": len(secret_text)},
        preparation=[{"requested_backend": "openrouter", "applied_backend": "openrouter", "accepted": True, "model": "deepseek/deepseek-v4.1-flash-1214"}],
        prep_entry="openrouter:deepseek/deepseek-v4.1-flash-1214",
        prep_fallback_used=False,
    )
    (take.path / "timing.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"schema": "fari.timing/1", "source": "espeak_dtw", "estimated": False}),
                json.dumps({"schema": "fari.timing/1", "source": "espeak_dtw", "estimated": False}),
                json.dumps({"schema": "fari.timing/1", "source": "envelope_pause", "estimated": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    r_prov = _run_fari(
        ["--config", str(cfg_path), "provenance", take.id, "--write", "--root", str(proj), "--json"],
        env=env,
    )
    assert r_prov.returncode == 0, r_prov.stderr
    doc = json.loads(r_prov.stdout)["result"]
    assert doc["schema"] == "fari.provenance/1"
    assert doc["ai_generated"] is True
    assert "AI-generated speech" in doc["disclosure"]
    assert doc["synthesizer"]["routes_used"] == ["openrouter:eleven-v4-turbo", "local:kokoro"]
    assert len(doc["synthesizer"]["fallbacks"]) == 1
    assert doc["cast"]["narrator"]["accent"] == "british"
    assert doc["source"]["source_sha256"] == "sha256:" + hashlib.sha256(secret_text.encode("utf-8")).hexdigest()
    assert "text" not in doc["source"]
    assert secret_text not in json.dumps(doc)
    assert doc["privacy"]["retention_claim"] == "zero"
    assert doc["privacy"]["training_claim"] == "none"
    assert doc["usage"]["total_usd"] == 0.0025
    assert doc["usage"]["cost_basis"] == "metered"
    assert doc["usage"]["chars_cached"] == len(secret_text)
    assert doc["usage_rights"]["terms_url"]
    assert doc["timing"] == {
        "timing_sources": {"espeak_dtw": 2, "envelope_pause": 1},
        "cue_count": 3,
        "estimated_count": 1,
    }
    assert (take.path / "provenance.json").is_file()
    reloaded = json.loads((take.path / "provenance.json").read_text(encoding="utf-8"))
    assert reloaded == doc


def test_export_embed_provenance_flac_opus_and_wav_verified_with_ffprobe(tmp_path):
    cfg_path = _write_cfg(tmp_path)
    proj = tmp_path / "exp-proj"
    env = _isolated_env(tmp_path)
    take = _make_take_with_audio(proj, route="local:kokoro", voice="bf_emma")
    expected_doc = provenance.build_take_provenance(take)
    expected_sha = provenance.provenance_digest(expected_doc)

    # FLAC: all custom tags appear in format.tags.
    flac_out = tmp_path / "out.flac"
    r_flac = _run_fari(
        [
            "--config", str(cfg_path),
            "--root", str(proj),
            "export", take.id,
            "--format", "flac",
            "--out", str(flac_out),
            "--embed-provenance",
            "--json",
        ],
        env=env,
    )
    assert r_flac.returncode == 0, r_flac.stderr or r_flac.stdout
    flac_res = json.loads(r_flac.stdout)["result"]
    assert flac_res["provenance_embedded"] is True
    assert flac_res["provenance_sha256"] == expected_sha
    probe_flac = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(flac_out)],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    ftags = probe_flac["format"]["tags"]
    assert ftags["ai_generated"] == "true"
    assert ftags["fari_take_id"] == take.id
    assert ftags["fari_provider"] == "local"
    assert ftags["fari_voice"] == "bf_emma"
    assert ftags["fari_provenance_sha256"] == expected_sha
    assert "Apache-2.0" in ftags["fari_usage_rights"]

    # Opus: Vorbis comment tags appear in stream tags.
    opus_out = tmp_path / "out.opus"
    r_opus = _run_fari(
        [
            "--config", str(cfg_path),
            "--root", str(proj),
            "export", take.id,
            "--format", "opus",
            "--out", str(opus_out),
            "--embed-provenance",
            "--json",
        ],
        env=env,
    )
    assert r_opus.returncode == 0, r_opus.stderr or r_opus.stdout
    opus_res = json.loads(r_opus.stdout)["result"]
    assert opus_res["provenance_embedded"] is True
    assert opus_res["provenance_sha256"] == expected_sha
    probe_opus = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(opus_out)],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    otags = probe_opus["streams"][0]["tags"]
    assert otags["ai_generated"] == "true"
    assert otags["fari_take_id"] == take.id
    assert otags["fari_provenance_sha256"] == expected_sha
    assert "Apache-2.0" in otags["fari_usage_rights"]

    # WAV: RIFF INFO standard tags (comment, copyright) appear in format.tags.
    wav_out = tmp_path / "out.wav"
    r_wav = _run_fari(
        [
            "--config", str(cfg_path),
            "--root", str(proj),
            "export", take.id,
            "--format", "wav",
            "--out", str(wav_out),
            "--embed-provenance",
            "--json",
        ],
        env=env,
    )
    assert r_wav.returncode == 0, r_wav.stderr or r_wav.stdout
    probe_wav = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(wav_out)],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    wtags = probe_wav["format"]["tags"]
    assert "AI-generated speech" in wtags["comment"]
    assert "Apache-2.0" in wtags["copyright"]

    # Default export without --embed-provenance does not add provenance_embedded.
    plain_out = tmp_path / "plain.wav"
    plain_res = export_mod.export_take(take, fmt="wav", out=plain_out)
    assert "provenance_embedded" not in plain_res

    # Retained Opus take remuxed with --embed-provenance keeps stream tags without re-encoding.
    opus_src_proj = tmp_path / "opus-src-proj"
    opus_take = _make_take_with_audio(opus_src_proj, route="local:kokoro", voice="bf_alice")
    opus_audio = opus_take.path / "audio.opus"
    subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", str(opus_take.path / "audio.wav"),
            "-ar", "48000", "-c:a", "libopus", "-b:a", "24k",
            "-y", str(opus_audio),
        ],
        check=True,
    )
    (opus_take.path / "audio.wav").unlink()
    opus_take.manifest["artifacts"]["audio"] = "audio.opus"
    opus_take.manifest["audio"] = {"format": "opus", "bitrate": 24}
    opus_take.write_manifest()
    remux_out = tmp_path / "remux.opus"
    remux_res = export_mod.export_take(
        opus_take, fmt="opus", out=remux_out, embed_provenance=True
    )
    assert remux_res["provenance_embedded"] is True
    assert remux_res["source"] == "take-audio"
    probe_remux = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream_tags", "-of", "json", str(remux_out)],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    rtags = probe_remux["streams"][0]["tags"]
    assert rtags["fari_take_id"] == opus_take.id
    assert rtags["fari_voice"] == "bf_alice"
    assert rtags["ai_generated"] == "true"
