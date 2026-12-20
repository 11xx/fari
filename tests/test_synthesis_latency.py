"""Startup, fallback and cleanup at the pipeline and daemon boundaries."""

import copy
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from fari import config, engine, pipeline, synth, synthd


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("FARI_SYNTH_PYTHON", sys.executable)
    settings = copy.deepcopy(config.DEFAULTS)
    settings["speech"]["play"] = False
    settings["library"]["keep"] = "nothing"

    @contextmanager
    def fake_oneshot(python, request, on_closer=None):
        yield iter([b"\x01\x00" * 240])

    monkeypatch.setattr(synth, "_oneshot", fake_oneshot)
    return settings


def test_residency_defaults_and_overrides(settings, tmp_path, monkeypatch):
    assert settings["daemon"]["idle_timeout"] == 120
    built = synth.build(settings["speech"], settings["daemon"])
    assert built.idle_timeout == synth.Synthesizer(built.voice, built.python).idle_timeout == 120
    calls = []
    monkeypatch.setattr(synthd, "serve", lambda path, idle, request: calls.append(idle))
    synthd.main(["--socket", str(tmp_path / "sock")])
    assert calls == [120]
    path = tmp_path / "config.toml"
    path.write_text("[daemon]\nidle_timeout = 300.0\n")
    assert config.load(path, {})[0]["daemon"]["idle_timeout"] == 300
    assert config.load(path, {"FARI_DAEMON_IDLE_TIMEOUT": "15"})[0]["daemon"]["idle_timeout"] == 15


@pytest.mark.parametrize("opt_out", [{"enabled": False}, {"idle_timeout": 0}])
def test_opt_out_never_contacts_a_daemon(settings, monkeypatch, opt_out):
    settings["daemon"].update(opt_out)
    monkeypatch.setattr(synth.Synthesizer, "ping", lambda self: pytest.fail("unexpected warmup"))
    monkeypatch.setattr(synth, "ensure_daemon", lambda *args: pytest.fail("unexpected connection"))
    result = pipeline.speak("The river is wide.", settings)
    assert result.synth_source == "oneshot"
    assert result.notices == []


@pytest.mark.parametrize("key", ["idle_timeout", "startup_timeout"])
@pytest.mark.parametrize("invalid", [-1, float("inf"), float("nan")])
def test_invalid_timeouts_are_named(settings, key, invalid):
    settings["daemon"][key] = invalid
    with pytest.raises(ValueError, match=f"daemon.{key}"):
        pipeline.speak("The river is wide.", settings)


def test_startup_overlaps_chunking_and_failure_is_paid_once(settings, monkeypatch):
    entered, chunked = threading.Event(), threading.Event()
    attempts = []
    original = pipeline.textlib.chunks

    def startup(*args):
        attempts.append(args)
        entered.set()
        assert chunked.wait(5)
        raise OSError("no socket")

    def chunks(*args):
        assert entered.wait(5)
        chunked.set()
        return original(*args)

    monkeypatch.setattr(synth, "ensure_daemon", startup)
    monkeypatch.setattr(pipeline.textlib, "chunks", chunks)
    settings["prep"].update(chunk_chars=20, first_chunk_chars=20)
    result = pipeline.speak("The river is wide.\n\nThe sea is blue.", settings)
    assert len(result.preparations) == 2
    assert len(attempts) == 1
    assert result.audio_seconds == 0.02
    assert len(result.notices) == 1
    assert "fari status" in result.notices[0]
    assert result.report()["notices"] == result.notices


def test_player_closes_even_if_encoder_cleanup_fails(settings, monkeypatch):
    closed = []
    settings["daemon"]["enabled"] = False
    settings["library"]["keep"] = "everything"

    class Sink:
        stopped = False

        def write(self, frame):
            pass

        def close(self):
            raise OSError("encoder failure")

    class Player(Sink):
        def close(self):
            closed.append(True)

    monkeypatch.setattr(pipeline.audio, "Player", lambda **kwargs: Player())
    monkeypatch.setattr(pipeline.audio, "open_sink", lambda *args: Sink())
    with pytest.raises(OSError, match="encoder failure"):
        pipeline.speak("The river is wide.", settings, play=True)
    assert closed == [True]


def test_timeout_reaps_the_unbound_child(runtime, monkeypatch):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    monkeypatch.setattr(synth, "spawn", lambda *args: process)
    try:
        voice = synth.Voice("af_heart", 1.0, "a", "cpu")
        assert synth.ensure_daemon(voice, Path(sys.executable), 600, 0.05) is None
        assert process.returncode is not None
    finally:
        process.kill()
        process.wait()


def test_failed_preload_releases_socket_and_lock(runtime, monkeypatch):
    path = synth.socket_path()

    def failed():
        raise RuntimeError("engine failure")

    monkeypatch.setattr(engine, "Engine", failed)
    with pytest.raises(RuntimeError, match="engine failure"):
        synthd.serve(path, 1.0, {"voice": "af_heart", "lang": "a", "device": "cpu"})
    assert not path.exists()
    assert synthd.serve(path, 0.02, None) == 0
    assert not path.exists()


def test_losing_the_daemon_lock_does_not_leak_descriptors(runtime, monkeypatch):
    path = synth.socket_path()
    lock = path.with_suffix(".lock")
    with lock.open("w") as owner:
        synthd.fcntl.flock(owner, synthd.fcntl.LOCK_EX)
        attempts = []
        flock = synthd.fcntl.flock

        def capture(file, operation):
            attempts.append(file if isinstance(file, int) else file.fileno())
            return flock(file, operation)

        monkeypatch.setattr(synthd.fcntl, "flock", capture)
        assert synthd.serve(path, 0.02, None) == 0
        with pytest.raises(OSError):
            os.fstat(attempts[0])


def test_abandoned_oneshot_reaps_a_busy_child(monkeypatch):
    popen = subprocess.Popen
    child = popen(
        [sys.executable, "-c", "import sys, time; sys.stdin.readline(); time.sleep(30)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    monkeypatch.setattr(synth.subprocess, "Popen", lambda *args, **kwargs: child)
    try:
        with synth._oneshot(Path(sys.executable), {"text": "The sea is blue."}):
            pass
        assert child.returncode is not None
        assert child.stdin.closed and child.stdout.closed
    finally:
        child.kill()
        child.wait()
