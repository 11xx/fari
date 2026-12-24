import os
import stat
import threading
import time

import pytest

from pathlib import Path

from fari import audio, config, synth, synthd


def test_an_explicit_interpreter_wins(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FARI_SYNTH_PYTHON", str(python))
    assert synth.interpreter("") == python


def test_an_unusable_explicit_interpreter_is_not_silently_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("FARI_SYNTH_PYTHON", str(tmp_path / "absent"))
    assert synth.interpreter("") is None


def test_the_environment_make_synth_builds_is_found(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("FARI_SYNTH_PYTHON", raising=False)
    python = synth.environment() / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n")
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    assert synth.interpreter("") == python


def test_without_any_engine_no_interpreter_is_offered(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("FARI_SYNTH_PYTHON", raising=False)
    monkeypatch.setattr(synth.importlib.util, "find_spec", lambda name: None)
    assert synth.interpreter("") is None


def test_the_package_root_is_importable_by_another_interpreter():
    root = synth.package_root()
    assert (root / "fari" / "synthd.py").exists()


def test_the_runtime_directory_is_private(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    root = synth.runtime_root()
    assert root.exists()
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o700
    assert synth.socket_path().parent == root


VOICE = synth.Voice(voice="af_heart", speed=1.0, lang="a", device="cpu")


def interpreter_exiting(tmp_path, status: int) -> Path:
    python = tmp_path / "python"
    python.write_text(f"#!/bin/sh\nexit {status}\n")
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    return python


def test_a_server_that_fails_to_start_ends_the_wait(runtime, tmp_path):
    """A broken synthesis interpreter is given up on at once, not after the timeout."""
    started = time.monotonic()
    assert synth.ensure_daemon(VOICE, interpreter_exiting(tmp_path, 1), 10.0, 30.0) is None
    assert time.monotonic() - started < 5


def test_a_server_that_defers_to_another_keeps_the_wait(runtime, tmp_path):
    """Exiting cleanly means another client's server holds the lock, so its socket is awaited."""
    other = threading.Timer(0.5, synthd.serve, args=(synth.socket_path(), 10.0, None))
    other.start()
    try:
        connection = synth.ensure_daemon(VOICE, interpreter_exiting(tmp_path, 0), 10.0, 30.0)
        assert connection is not None
        connection.close()
    finally:
        other.cancel()
        synth.stop()
        other.join(timeout=10)


def test_a_voice_becomes_a_complete_request():
    voice = synth.Voice(voice="af_heart", speed=1.25, lang="a", device="cpu")
    request = voice.request("hello")
    assert request == {
        "text": "hello",
        "voice": "af_heart",
        "speed": 1.25,
        "lang": "a",
        "device": "cpu",
    }


def test_only_a_waited_for_request_asks_for_short_opening_pieces():
    assert VOICE.request("hello", lead=True)["lead"] is True
    assert "lead" not in VOICE.request("hello")


@pytest.mark.parametrize("status", [1, 0])
def test_a_one_shot_interpreter_that_stops_early_is_named(tmp_path, status):
    python = interpreter_exiting(tmp_path, status)
    speech = synth.Synthesizer(voice=VOICE, python=python, use_daemon=False)
    with pytest.raises(ConnectionError, match=f"exited with status {status}") as caught:
        with speech.frames("Hello.") as stream:
            list(stream)
    assert str(python) in str(caught.value) and "fari doctor" in str(caught.value)


def test_the_bundled_cover_ships_with_the_package():
    assert audio.bundled_cover().is_file()


def test_headless_playback_asks_for_no_window(monkeypatch):
    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/mpv")
    command = audio.default_player()
    assert "--force-window=no" in command
    assert "--video=no" in command
    assert not [option for option in command if option.startswith("--external-file=")]
    assert command[-1] == "-"


def test_a_window_displays_the_cover_over_the_raw_stream(monkeypatch, tmp_path):
    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/mpv")
    art = tmp_path / "sleeve.png"
    art.write_bytes(b"")
    command = audio.default_player(True, art)
    assert f"--external-file={art}" in command
    assert "--vid=1" in command
    assert "--force-window=immediate" in command
    assert "--target-colorspace-hint=no" in command
    assert "--osd-level=2" in command
    assert "--force-window=no" not in command
    # The stream is still unframed PCM, whatever the window shows.
    assert "--demuxer=rawaudio" in command
    assert command[-1] == "-"


def test_an_unset_cover_falls_back_to_the_bundled_artwork():
    assert audio.cover_path("") == audio.bundled_cover()


def test_a_cover_that_is_not_there_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="speech.cover"):
        audio.cover_path(str(tmp_path / "absent.png"))


def test_the_synthesizer_is_asked_for_the_generation_rate(monkeypatch):
    """The listening pace is the player's business, never Kokoro's."""
    monkeypatch.setattr(synth, "interpreter", lambda configured="": Path("/usr/bin/python3"))
    speech = dict(config.DEFAULTS["speech"], speed=2.0, gen_speed=1.25)
    synthesizer = synth.build(speech, config.DEFAULTS["daemon"])
    assert synthesizer.voice.speed == 1.25


def test_the_player_is_told_the_listening_pace(monkeypatch):
    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/mpv")
    command = audio.default_player(False, None, 2.0)
    assert "--speed=2.0" in command
    # Time-stretching without it would raise the pitch as well as the pace.
    assert "--audio-pitch-correction=yes" in command


def test_a_playback_rate_of_zero_is_refused(monkeypatch):
    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/mpv")
    with pytest.raises(ValueError, match="playback speed"):
        audio.default_player(False, None, 0.0)
