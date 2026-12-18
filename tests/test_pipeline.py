import copy
import json
import shutil
from contextlib import contextmanager

import pytest

from fari import artifacts, config, pipeline, prep, synth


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
    manifest = json.loads((result.run_path / "manifest.json").read_text())
    assert manifest["phase"] == "complete"
    assert (result.run_path / "source.txt").read_text() == "One line.\n\nTwo lines.\n"
    assert (result.run_path / "speech.txt").read_text() == result.speech
    assert (result.run_path / manifest["artifacts"]["audio"]).exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Opus is encoded by ffmpeg")
def test_a_default_run_keeps_its_audio_as_opus(setup):
    """Retained audio is compact unless asked otherwise; WAV is 16 times larger."""
    configured, _ = setup
    result = pipeline.speak("One line.", configured)
    manifest = json.loads((result.run_path / "manifest.json").read_text())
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
    manifest = json.loads((result.run_path / "manifest.json").read_text())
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
    configured["artifacts"]["retain"] = False
    result = pipeline.speak("Some words.", configured)
    assert result.run_path is None
    assert not (artifacts.data_root() / "runs").exists()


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
    manifest = json.loads((result.run_path / "manifest.json").read_text())
    assert manifest["preparation"][0]["applied_backend"] == "deterministic"


@pytest.mark.parametrize("backend", ("pi", "antigravity"))
def test_harness_preparation_is_recorded_with_chunk_timings(setup, monkeypatch, backend):
    configured, _ = setup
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
    manifest = json.loads((result.run_path / "manifest.json").read_text())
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
    latest = artifacts.data_root() / "latest"
    manifest = json.loads((latest.resolve() / "manifest.json").read_text())
    assert manifest["phase"] == "failed"


def test_a_run_records_what_produced_its_audio(setup):
    configured, _ = setup
    result = pipeline.speak("The harbour was still.", configured)
    manifest = json.loads((result.run_path / "manifest.json").read_text())
    assert manifest["schema"] == "fari/run-2"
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
    run = artifacts.find("latest")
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
    manifest = json.loads((result.run_path / "manifest.json").read_text())
    assert manifest["phase"] == "stopped"


def test_a_caller_can_own_the_run_directory(setup, tmp_path):
    configured, _ = setup
    destination = tmp_path / "region-run"
    result = pipeline.speak("Some words.", configured, destination=destination)
    assert result.run_path == destination
    assert (destination / "source.txt").read_text() == "Some words."
    assert (destination / "speech.txt").read_text() == result.speech
    assert [path.name for path in destination.glob("audio.*")]
    # The embedding program keeps the record, so fari writes no run of its own.
    assert not (artifacts.data_root() / "runs").exists()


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
