"""The server loop, exercised without the synthesis engine.

``serve`` only touches the engine when it is asked to synthesize or preload, so
its lifetime — binding, exclusivity, ping, stop, and idle exit — is testable on
any machine.
"""

import shutil
import threading
import time
from pathlib import Path

import pytest

from fari import engine, protocol, synth, synthd


def start(preload: dict | None = None) -> tuple[Path, threading.Thread]:
    path = synth.socket_path()
    thread = threading.Thread(target=synthd.serve, args=(path, 10.0, preload), daemon=True)
    thread.start()
    for _ in range(200):
        if path.exists():
            break
        threading.Event().wait(0.01)
    return path, thread


@pytest.fixture
def server(runtime):
    path, thread = start()
    yield path, thread
    synth.stop()
    thread.join(timeout=10)


def test_a_ping_is_answered_and_the_server_stays(server):
    path, thread = server
    assert synth.connect(path) is not None
    connection = synth.connect(path)
    with connection, connection.makefile("rb") as stream:
        protocol.send_request(connection, {"command": "ping"})
        assert list(protocol.read_frames(stream)) == []
    assert thread.is_alive()


def test_stop_ends_the_server_and_removes_its_socket(server):
    path, thread = server
    assert synth.stop()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert not path.exists()


def test_stopping_nothing_is_reported_rather_than_raised(server):
    _, thread = server
    assert synth.stop()
    thread.join(timeout=10)
    assert not synth.stop()


def test_a_second_server_defers_to_the_one_holding_the_lock(server):
    path, _ = server
    assert synthd.serve(path, 10.0, None) == 0
    assert path.exists()
    assert synth.connect(path) is not None


def test_the_socket_is_private_to_its_owner(server):
    path, _ = server
    assert path.stat().st_mode & 0o077 == 0


class Unloadable:
    """An engine whose loading failed, as one whose numpy import broke does."""

    def preload(self, lang, voice, device):
        def wait():
            raise ImportError("cannot load module more than once per process")

        return wait

    def synthesize(self, request):
        self.preload(request["lang"], request["voice"], request["device"])()
        yield b""


def test_a_failed_load_is_reported_and_ends_the_server(runtime, monkeypatch):
    """The next request starts a fresh process instead of meeting the same failure."""
    monkeypatch.setattr(engine, "Engine", Unloadable)
    path, thread = start()
    request = {"text": "Hello.", "voice": "af_heart", "speed": 1.0, "lang": "a", "device": "cpu"}
    connection = synth.connect(path)
    with connection, connection.makefile("rb") as stream:
        protocol.send_request(connection, request)
        with pytest.raises(protocol.SynthesisError, match="ImportError: cannot load"):
            list(protocol.read_frames(stream))
    thread.join(timeout=5)
    alive = thread.is_alive()
    if alive:
        synth.stop()
        thread.join(timeout=10)
    assert not alive
    assert not path.exists()


def test_the_socket_answers_while_the_model_is_still_loading(runtime, tmp_path, monkeypatch):
    """A client connects at once; loading never holds the socket closed."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    path, thread = start({"lang": "a", "voice": "af_heart", "device": "cpu"})
    try:
        connection = synth.connect(path)
        with connection, connection.makefile("rb") as stream:
            protocol.send_request(connection, {"command": "ping"})
            assert list(protocol.read_frames(stream)) == []
    finally:
        synth.stop()
        thread.join(timeout=10)


def test_server_exits_promptly_when_socket_is_unlinked(runtime):
    path = synth.socket_path()
    thread = threading.Thread(
        target=synthd.serve,
        args=(path, 60.0, None),
        kwargs={"check_interval": 0.05},
        daemon=True,
    )
    thread.start()
    for _ in range(200):
        if path.exists():
            break
        threading.Event().wait(0.01)
    assert path.exists()

    t0 = time.monotonic()
    path.unlink()
    thread.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert not thread.is_alive()
    assert elapsed < 2.0


def test_server_exits_promptly_when_socket_directory_is_removed(tmp_path):
    subdir = tmp_path / "ephemeral-rt"
    subdir.mkdir(mode=0o700)
    path = subdir / "synth.sock"
    thread = threading.Thread(
        target=synthd.serve,
        args=(path, 60.0, None),
        kwargs={"check_interval": 0.05},
        daemon=True,
    )
    thread.start()
    for _ in range(200):
        if path.exists():
            break
        threading.Event().wait(0.01)
    assert path.exists()

    t0 = time.monotonic()
    shutil.rmtree(subdir)
    thread.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert not thread.is_alive()
    assert elapsed < 2.0
