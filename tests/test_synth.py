import os
import stat

from tts import synth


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
