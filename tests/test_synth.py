import os
import stat

import pytest

from tts import audio, synth


def test_an_explicit_interpreter_wins(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("TTS_SYNTH_PYTHON", str(python))
    assert synth.interpreter("") == python


def test_an_unusable_explicit_interpreter_is_not_silently_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("TTS_SYNTH_PYTHON", str(tmp_path / "absent"))
    assert synth.interpreter("") is None


def test_the_kokoro_command_points_at_its_own_environment(tmp_path, monkeypatch):
    root = tmp_path / "kokoro"
    (root / "bin").mkdir(parents=True)
    (root / ".venv/bin").mkdir(parents=True)
    command = root / "bin/kokoro-speak"
    command.write_text("#!/bin/sh\n")
    python = root / ".venv/bin/python"
    python.write_text("#!/bin/sh\n")
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    monkeypatch.delenv("TTS_SYNTH_PYTHON", raising=False)
    monkeypatch.setattr(synth.shutil, "which", lambda name: str(command))
    assert synth.interpreter("") == python


def test_the_package_root_is_importable_by_another_interpreter():
    root = synth.package_root()
    assert (root / "tts" / "synthd.py").exists()


def test_the_runtime_directory_is_private(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    root = synth.runtime_root()
    assert root.exists()
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o700
    assert synth.socket_path().parent == root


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
