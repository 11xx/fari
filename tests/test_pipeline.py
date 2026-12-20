import copy
import json
import shutil
from contextlib import contextmanager

import pytest

from fari import config, library, pipeline, prep, synth


class FakeSynthesizer:
    """Stands in for Kokoro: one frame per chunk, recorded in spoken order."""

    def __init__(self):
        self.spoken = []
        self.source = "fake"
        self.pinged = False
        self.voice = synth.Voice(voice="af_heart", speed=1.0, lang="a", device="cpu")

    def ping(self):
        self.pinged = True
        return True

    @contextmanager
    def frames(self, text, on_closer=None):
        self.spoken.append(text)
        yield iter([b"\x00\x01" * 12_000])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()
    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["play"] = False
    fake = FakeSynthesizer()
    monkeypatch.setattr(synth, "build", lambda speech, daemon: fake)
    monkeypatch.setattr(pipeline.synth, "build", lambda speech, daemon: fake)
    return configured, fake


def test_empty_text_is_refused(setup):
    configured, _ = setup
    with pytest.raises(ValueError, match="no text to speak"):
        pipeline.speak("   \n", configured)


def test_a_run_retains_source_speech_and_audio(setup):
    configured, _ = setup
    result = pipeline.speak("One line.\n\nTwo lines.\n", configured)
    assert result.run_path is not None
    take = library.Take.open_path(result.run_path)
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["phase"] == "complete"
    assert take.reading.source_path.read_text() == "One line.\n\nTwo lines.\n"
    assert (result.run_path / "speech.txt").read_text() == result.speech
    assert (result.run_path / manifest["artifacts"]["audio"]).exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Opus is encoded by ffmpeg")
def test_a_default_run_keeps_its_audio_as_opus(setup):
    """Retained audio is compact unless asked otherwise; WAV is 16 times larger."""
    configured, _ = setup
    result = pipeline.speak("One line.", configured)
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["artifacts"]["audio"] == "audio.opus"
    assert (result.run_path / "audio.opus").read_bytes()[:4] == b"OggS"
    assert not (result.run_path / "audio.wav").exists()
    assert result.notices == []


def test_without_ffmpeg_the_audio_is_kept_as_wav_and_said_so(setup, monkeypatch):
    configured, _ = setup
    found = shutil.which
    monkeypatch.setattr(
        pipeline.audio.shutil, "which", lambda name: None if name == "ffmpeg" else found(name)
    )
    result = pipeline.speak("One line.", configured)
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["artifacts"]["audio"] == "audio.wav"
    assert (result.run_path / "audio.wav").exists()
    assert result.notices == ["ffmpeg was not found, so the audio was kept as WAV"]


def test_chunks_are_spoken_in_order(setup):
    configured, fake = setup
    configured["prep"]["chunk_chars"] = 60
    configured["prep"]["first_chunk_chars"] = 30
    paragraphs = "\n\n".join(f"Paragraph number {n} of the document." for n in range(6))
    pipeline.speak(paragraphs, configured)
    assert len(fake.spoken) > 1
    positions = [fake.spoken.index(text) for text in fake.spoken]
    assert positions == sorted(positions)
    assert "number 0" in fake.spoken[0]
    assert "number 5" in fake.spoken[-1]
    for index in range(6):
        assert f"number {index}" in "".join(fake.spoken)


def test_the_model_is_loaded_while_the_first_chunk_prepares(setup):
    configured, fake = setup
    pipeline.speak("Some words.", configured)
    assert fake.pinged


def test_timings_record_when_audio_actually_started(setup):
    configured, _ = setup
    result = pipeline.speak("Some words.", configured)
    report = result.timings.report()
    assert report["first_audio_seconds"] >= report["first_prepared_seconds"]
    assert report["total_seconds"] >= report["first_audio_seconds"]
    assert result.audio_seconds == pytest.approx(0.5, abs=0.01)


def test_retention_can_be_switched_off(setup):
    configured, _ = setup
    configured["library"]["keep"] = "nothing"
    result = pipeline.speak("Some words.", configured)
    assert result.run_path is None
    assert not library.default_root().exists()


def test_a_fallback_is_recorded_against_the_chunk_that_caused_it(setup, monkeypatch):
    from fari import credentials

    configured, _ = setup
    configured["prep"]["enabled"] = True
    configured["prep"]["backend"] = "groq"
    configured["routing"]["zdr"] = False
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    configured["keys"] = {
        "groq": {"tier": "paid", "key_fingerprint": credentials.fingerprint("test-groq-key")}
    }

    def refuse(text, model, timeout):
        raise OSError("rate limited")

    monkeypatch.setitem(prep.CORRECTORS, "groq", refuse)
    result = pipeline.speak("Some words.", configured)
    assert result.fallbacks == ["rate limited"]
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["preparation"][0]["applied_backend"] == "deterministic"


@pytest.mark.parametrize("backend", ("pi", "antigravity"))
def test_harness_preparation_is_recorded_with_chunk_timings(setup, monkeypatch, backend):
    configured, _ = setup
    configured["speech"]["expression"] = "clean"
    configured["prep"].update(enabled=True, backend=backend)
    configured["routing"]["allow_subscription_cli"] = True
    monkeypatch.setitem(
        prep.CORRECTORS,
        backend,
        lambda text, model, timeout: prep.PrepOutput(
            text=text, session_ref="conv-persisted-42" if backend == "antigravity" else None
        ),
    )
    result = pipeline.speak("Some words.", configured)
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["preparation"][0]["requested_backend"] == backend
    assert manifest["preparation"][0]["applied_backend"] == backend
    assert manifest["timings"]["first_prepared_seconds"] is not None
    if backend == "antigravity":
        assert manifest["preparation"][0]["session_ref"] == "conv-persisted-42"


def test_disabled_prep_skips_configured_backend_and_runs_deterministic_cleanup(setup, monkeypatch):
    configured, _ = setup
    configured["prep"].update(enabled=False, backend="antigravity", model="gemini-helium")
    # Subscription CLI is NOT opted in, yet disabled prep must succeed locally without calling it.
    monkeypatch.setitem(
        prep.CORRECTORS,
        "antigravity",
        lambda *a, **k: pytest.fail("disabled prep backend must not be invoked"),
    )
    result = pipeline.speak("# Heading\n\n**Bold** text from https://example.com/a/b.", configured)
    assert "Heading" in result.speech
    assert "Bold text from example.com." in result.speech
    assert "**" not in result.speech
    assert "https://" not in result.speech


def test_enabled_prep_without_backend_is_refused(setup):
    configured, _ = setup
    configured["prep"].update(enabled=True, backend="")
    with pytest.raises(ValueError, match="no prep.backend is configured"):
        pipeline.speak("Some words.", configured)


def test_a_failure_marks_the_run_failed(setup, monkeypatch):
    configured, fake = setup

    @contextmanager
    def explode(text, on_closer=None):
        raise RuntimeError("synthesis died")
        yield

    monkeypatch.setattr(fake, "frames", explode)
    with pytest.raises(RuntimeError, match="synthesis died"):
        pipeline.speak("Some words.", configured)
    latest = library.default_root() / "latest"
    manifest = json.loads((latest.resolve() / "take.json").read_text())
    assert manifest["phase"] == "failed"


def test_a_run_records_what_produced_its_audio(setup):
    configured, _ = setup
    result = pipeline.speak("The harbour was still.", configured)
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["schema"] == "fari.take/1"
    assert manifest["title"] == "The harbour was still."
    assert manifest["synthesizer"]["engine"] == "kokoro-onnx"
    assert manifest["synthesizer"]["voice"] == "af_heart"
    assert manifest["synthesizer"]["model"].startswith("onnx-community/Kokoro-82M")
    assert manifest["audio"]["format"] in {"opus", "wav"}


def test_an_interrupted_run_says_so_and_keeps_what_it_spoke(setup, monkeypatch):
    """Ctrl-C, a closed terminal and a kill all end in `interrupted`, not `speaking`."""
    configured, fake = setup
    configured["prep"]["chunk_chars"] = 40
    configured["prep"]["first_chunk_chars"] = 20
    spoken = fake.frames

    @contextmanager
    def interrupt_second(text, on_closer=None):
        if fake.spoken:
            raise KeyboardInterrupt
        with spoken(text) as stream:
            yield stream

    monkeypatch.setattr(fake, "frames", interrupt_second)
    with pytest.raises(KeyboardInterrupt):
        pipeline.speak("First paragraph here.\n\nSecond paragraph here.", configured)
    run = library.find_take_for_replay(library.default_root(), "latest")
    assert run.manifest["phase"] == "interrupted"
    # Each chunk's text is kept as it goes to synthesis, the interrupted one too.
    assert (run.path / "speech.txt").read_text() == (
        "First paragraph here.\n\nSecond paragraph here.\n"
    )


class ClosingPlayer:
    """A player the listener closes after its first frame."""

    def __init__(self, **options):
        self.frames = 0
        self.stopped = False
        self.waited = False

    def write(self, chunk):
        self.frames += 1
        self.stopped = True

    def close(self):
        pass

    def wait(self):
        self.waited = True


def test_closing_the_player_stops_synthesis_and_the_run_says_so(setup, monkeypatch):
    configured, fake = setup
    configured["speech"]["play"] = True
    configured["speech"]["window"] = False
    configured["prep"]["chunk_chars"] = 40
    configured["prep"]["first_chunk_chars"] = 20
    players = []
    monkeypatch.setattr(
        pipeline.audio, "Player", lambda **options: players.append(ClosingPlayer()) or players[-1]
    )
    paragraphs = "\n\n".join(f"Paragraph number {n} here." for n in range(5))
    result = pipeline.speak(paragraphs, configured)
    assert result.stopped
    assert len(fake.spoken) == 1
    assert not players[0].waited
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["phase"] == "stopped"


def test_a_caller_can_own_the_run_directory(setup, tmp_path):
    configured, _ = setup
    destination = tmp_path / "region-run"
    result = pipeline.speak("Some words.", configured, destination=destination)
    assert result.run_path == destination
    assert (destination / "source.txt").read_text() == "Some words."
    assert (destination / "speech.txt").read_text() == result.speech
    assert [path.name for path in destination.glob("audio.*")]
    # The embedding program keeps the record, so fari writes no library entry of its own.
    assert not library.default_root().exists()


def test_the_report_carries_what_a_caller_needs_to_record(setup, tmp_path):
    configured, _ = setup
    result = pipeline.speak("Some words.", configured, destination=tmp_path / "run")
    report = result.report()
    assert report["synthesis"] == "fake"
    assert report["preparation"][0]["applied_backend"] == "deterministic"
    assert report["timings"]["first_audio_seconds"] is not None


def test_a_caller_that_already_kept_the_input_is_not_given_a_copy(setup, tmp_path):
    configured, _ = setup
    destination = tmp_path / "region-run"
    result = pipeline.speak(
        "Some words.", configured, destination=destination, retain_source=False
    )
    assert not (destination / "source.txt").exists()
    assert (destination / "speech.txt").read_text() == result.speech
    assert [path.name for path in destination.glob("audio.*")]


def test_a_run_resolves_the_image_its_window_will_display():
    speech = copy.deepcopy(config.DEFAULTS["speech"])
    settings = pipeline.playback(speech)
    assert settings["window"] is True
    assert settings["cover"] == pipeline.audio.bundled_cover()


def test_a_headless_run_resolves_no_image():
    speech = copy.deepcopy(config.DEFAULTS["speech"])
    speech["window"] = False
    assert pipeline.playback(speech) == {
        "command": "auto",
        "window": False,
        "cover": None,
        "speed": 1.0,
        "linger": 600.0,
    }


def test_the_listening_pace_reaches_the_player_and_not_the_synthesizer():
    """Kokoro generating faster speech would change how words are pronounced."""
    speech = copy.deepcopy(config.DEFAULTS["speech"])
    speech["speed"] = 2.0
    assert pipeline.playback(speech)["speed"] == 2.0
    assert speech["gen_speed"] == 1.0


def test_prep_entry_selection_precedence_and_fallback_telemetry(setup, tmp_path, monkeypatch):
    from fari import cli, credentials, telemetry

    configured, _ = setup
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    seen: list[tuple[str, str, str]] = []

    def fake_or(text, model, timeout, api_key=None, *, effort="lowest"):
        seen.append(("openrouter", model, effort))
        return f"OR:{text}"

    def fake_groq(text, model, timeout, api_key=None, *, effort="lowest"):
        seen.append(("groq", model, effort))
        return f"GROQ:{text}"

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_or)
    monkeypatch.setitem(prep.CORRECTORS, "groq", fake_groq)

    # 1. prep.entry selects backend, model, and effort over prep.backend/prep.model.
    cfg1 = copy.deepcopy(configured)
    cfg1["speech"]["expression"] = "clean"
    cfg1["routing"]["zdr"] = False
    cfg1["keys"] = {
        "groq": {"tier": "paid", "key_fingerprint": credentials.fingerprint("test-groq-key")}
    }
    cfg1["prep"].update(
        enabled=True,
        backend="openrouter",
        model="deepseek/deepseek-v4.1-flash-1214",
        entry="groq:qwen/qwen3.8-27b#medium",
    )
    cfg1["prep_entries"] = {
        "groq:qwen/qwen3.8-27b#medium": {
            "backend": "groq",
            "model": "qwen/qwen3.8-27b",
            "effort": "medium",
            "label": "Qwen 3.8 27B Med",
            "short": "Qwen 3.8",
            "enabled": True,
            "hidden": False,
        }
    }
    res1 = pipeline.speak("Hello entry.", cfg1)
    assert seen == [("groq", "qwen/qwen3.8-27b", "medium")]
    assert "GROQ:Hello entry." in res1.speech
    manifest1 = json.loads((res1.run_path / "take.json").read_text())
    assert manifest1["prep_entry"] == "groq:qwen/qwen3.8-27b#medium"
    assert manifest1["prep_fallback_used"] is False
    assert manifest1["preparation"][0]["prep_entry"] == "groq:qwen/qwen3.8-27b#medium"
    assert manifest1["preparation"][0]["prep_fallback_used"] is False

    # 2. Disabled prep.entry falls back to prep.backend/prep.model.
    seen.clear()
    cfg2 = copy.deepcopy(cfg1)
    cfg2["prep_entries"]["groq:qwen/qwen3.8-27b#medium"]["enabled"] = False
    res2 = pipeline.speak("Hello disabled.", cfg2)
    assert seen == [("openrouter", "deepseek/deepseek-v4.1-flash-1214", "lowest")]
    assert "OR:Hello disabled." in res2.speech

    # 3. CLI --prep-backend takes precedence over prep.entry.
    seen.clear()
    cfg3 = copy.deepcopy(cfg1)
    parser = cli.build_parser(tmp_path / "absent.toml", cfg3)
    cli.apply_overrides(cfg3, parser.parse_args(["speak", "--prep-backend", "openrouter", "Hi"]))
    assert cfg3["prep"]["entry"] == ""
    pipeline.speak("Hello cli.", cfg3)
    assert seen == [("openrouter", "deepseek/deepseek-v4.1-flash-1214", "lowest")]

    # 4. Failing primary entry runs fallback_entry and records it in manifest and telemetry.
    seen.clear()

    def failing_groq(text, model, timeout, api_key=None, *, effort="lowest"):
        seen.append(("groq", model, effort))
        raise OSError("groq transient failure")

    monkeypatch.setitem(prep.CORRECTORS, "groq", failing_groq)
    cfg4 = copy.deepcopy(cfg1)
    cfg4["prep"]["fallback_entry"] = "openrouter:deepseek/deepseek-v4.1-flash-1214"
    res4 = pipeline.speak("Hello fallback.", cfg4)
    assert seen == [
        ("groq", "qwen/qwen3.8-27b", "medium"),
        ("openrouter", "deepseek/deepseek-v4.1-flash-1214", "lowest"),
    ]
    assert "OR:Hello fallback." in res4.speech
    assert res4.fallbacks == []
    manifest4 = json.loads((res4.run_path / "take.json").read_text())
    assert manifest4["prep_entry"] == "openrouter:deepseek/deepseek-v4.1-flash-1214"
    assert manifest4["prep_fallback_used"] is True
    assert manifest4["preparation"][0]["applied_backend"] == "openrouter"
    assert manifest4["preparation"][0]["prep_entry"] == "openrouter:deepseek/deepseek-v4.1-flash-1214"
    assert manifest4["preparation"][0]["prep_fallback_used"] is True

    events = telemetry.read_events()
    assert events[-1]["prep_entry"] == "openrouter:deepseek/deepseek-v4.1-flash-1214"
    assert events[-1]["prep_fallback_used"] is True

    # 5. Unavailable primary entry with available fallback_entry runs fallback_entry directly.
    seen.clear()
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("AUTHINFO", str(tmp_path / "missing-authinfo"))
    cfg5 = copy.deepcopy(configured)
    cfg5["speech"]["expression"] = "clean"
    cfg5["prep"].update(
        enabled=True,
        entry="groq:qwen/qwen3.8-27b",
        fallback_entry="openrouter:deepseek/deepseek-v4.1-flash-1214",
    )
    res5 = pipeline.speak("Hello unavailable primary.", cfg5)
    assert seen == [("openrouter", "deepseek/deepseek-v4.1-flash-1214", "lowest")]
    assert "OR:Hello unavailable primary." in res5.speech
    manifest5 = json.loads((res5.run_path / "take.json").read_text())
    assert manifest5["prep_entry"] == "openrouter:deepseek/deepseek-v4.1-flash-1214"
    assert manifest5["prep_fallback_used"] is True

    # 6. Both primary and fallback failing yields deterministic text.
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setitem(
        prep.CORRECTORS,
        "openrouter",
        lambda t, m, o, api_key=None, *, effort="lowest": (_ for _ in ()).throw(OSError("or down")),
    )
    res6 = pipeline.speak("Hello deterministic.", cfg4)
    assert res6.speech.strip() == "Hello deterministic."
    assert len(res6.fallbacks) == 1
    manifest6 = json.loads((res6.run_path / "take.json").read_text())
    assert manifest6["preparation"][0]["applied_backend"] == "deterministic"
    assert manifest6["prep_fallback_used"] is False


def test_unknown_prep_entry_emits_run_notice_and_falls_back_to_deterministic(setup, tmp_path, monkeypatch):
    from fari import status as status_mod

    configured, _ = setup
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    called: list[str] = []

    def fail_if_called(backend_name: str):
        def _fn(text, model, timeout, api_key=None, *, effort="lowest"):
            called.append(f"{backend_name}:{model}")
            return text

        return _fn

    for name in ("openrouter", "groq", "gemini", "openai"):
        monkeypatch.setitem(prep.CORRECTORS, name, fail_if_called(name))

    cfg = copy.deepcopy(configured)
    cfg["prep"].update(
        enabled=True,
        backend="openrouter",
        entry="groq:openai/gpt-oss-20b",
        fallback_entry="openrouter:mistralai/mistral-small-3.2-24b-instruct",
    )

    events: list[dict[str, object]] = []

    class _CaptureStatus(status_mod.StatusEmitter):
        def __init__(self) -> None:
            super().__init__()

        def emit(self, event: str, **fields: object) -> None:
            events.append({"event": event, **fields})

    result = pipeline.speak("Hello **world**.", cfg, status=_CaptureStatus())
    assert called == []
    assert result.speech.strip() == "Hello world."
    assert any(
        "groq:openai/gpt-oss-20b" in notice and "deterministic cleanup" in notice
        for notice in result.notices
    )
    assert any(
        "openrouter:mistralai/mistral-small-3.2-24b-instruct" in notice
        for notice in result.notices
    )
    notice_events = [e for e in events if e.get("event") == "notice"]
    assert any("groq:openai/gpt-oss-20b" in str(e.get("message", "")) for e in notice_events)
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["preparation"][0]["applied_backend"] == "deterministic"

